//! Query sets: GPU timestamps (DECISIONS.md #35).
//!
//! A [`QuerySet`] holds `count` timestamps written by the GPU: at the beginning and end of a
//! pass ([`CommandEncoder::begin_render_pass_with_timestamps`](crate::CommandEncoder::begin_render_pass_with_timestamps)),
//! between passes ([`CommandEncoder::write_timestamp`](crate::CommandEncoder::write_timestamp))
//! or inside them (`write_timestamp` on a pass), each with its optional feature.
//! [`CommandEncoder::resolve_query_set`](crate::CommandEncoder::resolve_query_set) copies them
//! as `u64` ticks into a `QUERY_RESOLVE | COPY_SRC` buffer, from where
//! [`Device::read_buffer_async`](crate::Device::read_buffer_async) reads them back without
//! blocking; [`Device::timestamp_period`](crate::Device::timestamp_period) converts ticks to
//! nanoseconds. The null backend resolves every timestamp to zero.

use crate::{QuerySet, ResourceKind, RhiError};

/// The most queries a [`QuerySet`] may hold (WebGPU's limit).
///
/// ```
/// assert_eq!(pragma_rhi::QUERY_SET_MAX_QUERIES, 4096);
/// ```
pub const QUERY_SET_MAX_QUERIES: u32 = 4096;

/// The bytes one resolved query takes in the destination buffer: a `u64`.
///
/// ```
/// assert_eq!(pragma_rhi::QUERY_SIZE, 8);
/// ```
pub const QUERY_SIZE: u64 = 8;

/// The alignment of the destination offset of
/// [`CommandEncoder::resolve_query_set`](crate::CommandEncoder::resolve_query_set).
///
/// ```
/// assert_eq!(pragma_rhi::QUERY_RESOLVE_BUFFER_ALIGNMENT, 256);
/// ```
pub const QUERY_RESOLVE_BUFFER_ALIGNMENT: u64 = 256;

/// What a [`QuerySet`] measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum QueryType {
    /// GPU timestamps in ticks of [`Device::timestamp_period`](crate::Device::timestamp_period)
    /// nanoseconds; needs [`Features::TIMESTAMP_QUERY`](crate::Features::TIMESTAMP_QUERY).
    #[default]
    Timestamp,
}

/// How to create a [`QuerySet`].
///
/// ```
/// use pragma_rhi::{DeviceDescriptor, Features, Instance, InstanceDescriptor, QuerySetDescriptor, QueryType};
///
/// let adapter = Instance::new(&InstanceDescriptor::null()).adapters().remove(0);
/// let mut device = adapter.request_device_with_features(&DeviceDescriptor::default(), Features::TIMESTAMP_QUERY)?;
/// // Two timestamps per pass of a frame with eight passes.
/// let timings = device.create_query_set(&QuerySetDescriptor { label: Some("pass timings"), ty: QueryType::Timestamp, count: 16 })?;
/// assert_eq!(device.query_set_info(timings)?.count, 16);
/// # Ok::<(), pragma_rhi::RhiError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct QuerySetDescriptor<'a> {
    /// A debug label.
    pub label: Option<&'a str>,
    /// What the queries measure.
    pub ty: QueryType,
    /// The number of queries, `1..=QUERY_SET_MAX_QUERIES`.
    pub count: u32,
}

/// What a [`QuerySet`] was created with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct QuerySetInfo {
    /// What the queries measure.
    pub ty: QueryType,
    /// The number of queries.
    pub count: u32,
}

/// The timestamps a pass writes at its beginning and its end; at least one index is given and
/// they differ.
///
/// ```
/// use pragma_rhi::{PassTimestampWrites, QuerySet};
///
/// # fn timed(timings: QuerySet) -> PassTimestampWrites {
/// // Pass 3 of the frame writes queries 6 and 7.
/// PassTimestampWrites::new(timings, 6, 7)
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PassTimestampWrites {
    /// The query set written.
    pub query_set: QuerySet,
    /// The query written when the pass begins, if any.
    pub beginning_of_pass_write_index: Option<u32>,
    /// The query written when the pass ends, if any.
    pub end_of_pass_write_index: Option<u32>,
}

impl PassTimestampWrites {
    /// Both timestamps: `beginning` when the pass begins, `end` when it ends.
    #[must_use]
    pub const fn new(query_set: QuerySet, beginning: u32, end: u32) -> Self {
        Self {
            query_set,
            beginning_of_pass_write_index: Some(beginning),
            end_of_pass_write_index: Some(end),
        }
    }
}

pub(crate) fn validate_query_set(desc: &QuerySetDescriptor<'_>) -> Result<QuerySetInfo, RhiError> {
    const KIND: ResourceKind = ResourceKind::QuerySet;
    if desc.count == 0 {
        return Err(RhiError::invalid(KIND, "count is zero"));
    }
    if desc.count > QUERY_SET_MAX_QUERIES {
        return Err(RhiError::limit(
            "QUERY_SET_MAX_QUERIES",
            desc.count,
            QUERY_SET_MAX_QUERIES,
        ));
    }
    Ok(QuerySetInfo {
        ty: desc.ty,
        count: desc.count,
    })
}
