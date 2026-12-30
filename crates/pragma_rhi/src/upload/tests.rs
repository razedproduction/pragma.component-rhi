//! Readbacks reuse their staging buffers (DECISIONS.md #81).
use crate::*;

type T = Result<(), Box<dyn std::error::Error>>;

/// How many reads of [`picks`] can be in flight on a GPU, whose pace is its own: twelve that
/// are waited for and the dropped ones between them, with room.
#[cfg(feature = "native")]
const MOST_IN_FLIGHT: usize = 40;

/// A device whose submissions stay in flight for a while.
fn null() -> Device {
    let null = InstanceDescriptor {
        backends: Backends::NULL,
        null: NullConfig {
            latency: 2,
            ..NullConfig::default()
        },
    };
    let adapter = Instance::new(&null).adapters().remove(0);
    adapter
        .request_device(&DeviceDescriptor::default())
        .unwrap()
}

#[cfg(feature = "native")]
fn vulkan() -> Result<Device, Box<dyn std::error::Error>> {
    let desc = InstanceDescriptor {
        backends: Backends::VULKAN,
        ..InstanceDescriptor::default()
    };
    let instance = Instance::try_new(&desc, Provider::Native)?;
    let adapter = instance.try_adapters()?.into_iter().next();
    Ok(adapter
        .ok_or("no adapter")?
        .request_device(&DeviceDescriptor::default())?)
}

fn source(d: &mut Device, words: u32) -> Result<Buffer, RhiError> {
    let bytes: Vec<u8> = (0..words).flat_map(u32::to_le_bytes).collect();
    let buffer = d.create_buffer(&BufferDescriptor {
        label: None,
        size: bytes.len() as u64,
        usage: BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
    })?;
    d.write_buffer(buffer, 0, &bytes)?;
    Ok(buffer)
}

/// Every frame asks for a few reads of different sizes and takes what is ready, as picking
/// does; one is dropped unread. Returns the staging buffers made in the first 20 of 60 frames
/// and in all, for 240 reads.
fn picks(d: &mut Device) -> Result<[usize; 2], Box<dyn std::error::Error>> {
    let from = source(d, 4096)?;
    let live = d.live(ResourceKind::Buffer);
    let mut pending = std::collections::VecDeque::new();
    let mut warm = 0;
    for frame in 0..60_u64 {
        if frame == 20 {
            warm = d.readbacks.made;
        }
        d.begin_frame()?;
        for (n, size) in [4, 256, 300].into_iter().enumerate() {
            let at = frame.saturating_add(n as u64).saturating_mul(4);
            pending.push_back((at, size, d.read_buffer_async(from, at, size)?));
        }
        drop(d.read_buffer_async(from, 0, 16)?);
        d.end_frame()?;
        while let Some((at, size, mut read)) = pending.pop_front() {
            let done = d.poll_readback(&mut read);
            // The device may fall behind; the bound of what is pending stays.
            let done = match done {
                None if pending.len() >= 9 => Some(d.wait_readback(read)),
                None => {
                    pending.push_front((at, size, read));
                    break;
                }
                done => done,
            };
            let first = u32::try_from(at / 4)?;
            let expected: Vec<u8> = (first..)
                .take(usize::try_from(size / 4)?)
                .flat_map(u32::to_le_bytes)
                .collect();
            // No byte of another read, and not one more than was asked for.
            assert_eq!(done.ok_or("ready")??, expected, "frame {frame}");
        }
    }
    let made = [warm, d.readbacks.made];
    println!("staging buffers made in 20 frames and in 60: {made:?}");
    pending.clear();
    d.wait_idle()?;
    d.poll()?;
    assert_eq!(d.live(ResourceKind::Buffer), live, "idle ones are not live");
    Ok(made)
}

#[test]
fn readbacks_reuse_their_staging() -> T {
    let [warm, all] = picks(&mut null())?;
    assert_eq!(all, warm, "a frame made a staging buffer");
    Ok(())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_readbacks_reuse_their_staging() -> T {
    let [_, all] = picks(&mut vulkan()?)?;
    assert!(all <= MOST_IN_FLIGHT, "{all}");
    Ok(())
}

/// What a burst leaves behind is bounded, and a large buffer is never kept.
#[test]
fn few_idle_staging_buffers_are_kept() -> T {
    let mut d = null();
    let from = source(&mut d, 1 << 18)?;
    d.wait_idle()?;
    let before = d.allocated_bytes().ok_or("null counts")?;
    let reads = (0..500)
        .map(|n| d.read_buffer_async(from, 0, if n % 5 == 0 { 1 << 20 } else { 256 }))
        .collect::<Result<Vec<_>, _>>()?;
    drop(reads);
    d.wait_idle()?;
    d.poll()?;
    d.wait_idle()?;
    let kept = d.allocated_bytes().ok_or("null counts")? - before;
    assert!(kept <= 64 * 256, "{kept} bytes kept");
    Ok(())
}

/// The limit has a name, and is one of what is pending, not of what was ever read.
#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_names_the_limit_of_pending_readbacks() -> T {
    let mut d = vulkan()?;
    let from = source(&mut d, 64)?;
    let mut pending = Vec::new();
    let error = loop {
        match d.read_buffer_async(from, 0, 256) {
            Ok(read) => pending.push(read),
            Err(e) => break e,
        }
        if pending.len() > 5000 {
            return Err("no limit".into());
        }
    };
    println!("{} reads pending, then {error}", pending.len());
    let RhiError::LimitExceeded { limit, max, .. } = error else {
        return Err(error.into());
    };
    assert_eq!(limit, "live_memory_allocations");
    assert!(max <= 4096 && pending.len() < 4096);
    for read in pending {
        d.wait_readback(read)?;
    }
    let read = d.read_buffer_async(from, 0, 256)?;
    assert_eq!(d.wait_readback(read)?.len(), 256);
    Ok(())
}

/// Uploads the device cannot submit on their own are reported and gone, and nothing after them
/// fails for their sake (DECISIONS.md #112).
#[test]
fn uploads_that_fail_on_their_own_do_not_come_back() -> T {
    let mut d = null();
    let to = source(&mut d, 4)?;
    d.upload_buffer(to, 0, &[1; 8])?;
    // A copy no submission can run: its texture is not there.
    let stale = d.create_texture(&TextureDescriptor {
        usage: TextureUsages::COPY_DST,
        ..TextureDescriptor::default()
    })?;
    d.textures.remove(stale)?;
    let staging = d.belt.chunks.first().ok_or("a chunk")?.buffer;
    d.belt
        .encoder
        .as_mut()
        .ok_or("pending")?
        .copy_buffer_to_texture(
            TexelCopyBufferInfo {
                buffer: staging,
                layout: TexelCopyBufferLayout::default(),
            },
            TexelCopyTextureInfo::new(stale),
            Extent3d::default(),
        );
    let Err(RhiError::UploadsDiscarded {
        uploads: 2,
        bytes: 8,
        reason,
        ..
    }) = d.submit([CommandEncoder::new(None).finish()])
    else {
        return Err("the uploads are reported".into());
    };
    assert!(matches!(*reason, RhiError::StaleHandle { .. }));
    assert_eq!(d.upload_stats().pending, 0);
    d.upload_buffer(to, 0, &[2; 8])?;
    d.submit([])?;
    assert_eq!(d.read_buffer(to, 0, 8)?, [2; 8]);
    d.destroy_buffer(to)?;
    Ok(())
}

/// Too little memory for the record of an upload is an error of that upload, not of every later
/// submission.
#[test]
fn a_lack_of_memory_does_not_stick_to_the_belt() -> T {
    let mut d = null();
    let to = source(&mut d, 4)?;
    let failed = || {
        CommandEncoder::from_buffer(CommandBuffer {
            label: None,
            commands: Vec::new(),
            out_of_memory: true,
        })
    };
    d.belt.encoder = Some(failed());
    assert!(matches!(
        d.upload_buffer(to, 0, &[1; 8]),
        Err(RhiError::OutOfMemory { .. })
    ));
    d.upload_buffer(to, 0, &[2; 8])?;
    d.submit([])?;
    assert_eq!(d.read_buffer(to, 0, 8)?, [2; 8]);
    // One that got there all the same is reported once.
    d.belt.encoder = Some(failed());
    assert!(matches!(
        d.flush_uploads(),
        Err(RhiError::UploadsDiscarded { reason, .. })
            if matches!(*reason, RhiError::OutOfMemory { .. })
    ));
    assert_eq!(d.flush_uploads()?, None);
    Ok(())
}

/// What loading a level needed goes back when the program asks for it, and only what nothing
/// uses: chunks with waiting uploads or in flight stay.
fn trims(d: &mut Device) -> T {
    let to = d.create_buffer(&BufferDescriptor {
        label: None,
        size: 4 << 20,
        usage: BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
    })?;
    let live = d.live(ResourceKind::Buffer);
    assert_eq!(d.trim_uploads()?, 0);
    let bytes = vec![7; 1 << 20];
    for part in 0..4 {
        d.upload_buffer(to, part << 20, &bytes)?;
    }
    assert_eq!(d.upload_stats().allocated, 4 << 20);
    // Nothing of it is lost while it waits.
    assert_eq!(d.trim_uploads()?, 0);
    let index = d.submit([])?;
    d.wait(index)?;
    d.upload_buffer(to, 0, &[8; 256])?;
    assert_eq!(d.trim_uploads()?, 3 << 20);
    let stats = d.upload_stats();
    assert_eq!((stats.chunks, stats.allocated), (1, 1 << 20));
    let read = d.read_buffer(to, 0, 512)?;
    assert_eq!(read, [[8; 256], [7; 256]].concat());
    // The staging buffers of readbacks are of the same kind.
    let kept = d.read_buffer_async(to, 0, 4096)?;
    assert_eq!(
        d.wait_readback(kept)?,
        [vec![8; 256], vec![7; 3840]].concat()
    );
    d.wait_idle()?;
    assert_eq!(d.trim_uploads()?, (1 << 20) + 4096);
    assert_eq!(d.upload_stats().allocated, 0);
    assert_eq!(d.live(ResourceKind::Buffer), live);
    // And the belt grows again.
    d.upload_buffer(to, 0, &[9; 4])?;
    assert_eq!(d.read_buffer(to, 0, 4)?, [9; 4]);
    d.simulate_device_loss();
    assert_eq!(d.trim_uploads(), Err(RhiError::DeviceLost));
    Ok(())
}

#[test]
fn unused_upload_memory_is_returned() -> T {
    trims(&mut null())
}

#[cfg(feature = "native")]
#[test]
#[ignore = "requires Vulkan 1.2 with timelines"]
fn native_unused_upload_memory_is_returned() -> T {
    let mut d = vulkan()?;
    trims(&mut d)
}
