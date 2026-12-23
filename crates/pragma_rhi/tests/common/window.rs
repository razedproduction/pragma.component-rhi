//! A bare window for tests and the `rhi_window` example (DECISIONS.md #71): Win32, Xlib, Xcb and
//! Wayland, without a windowing dependency. The system libraries of Linux are opened at run
//! time, so neither their development packages nor a display is needed to build.
//!
//! This is the only unsafe code of the presentation tests. A window belongs to the thread that
//! opened it: open, use and drop it there.
#![allow(
    unsafe_code,
    dead_code,
    clippy::expect_used,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::missing_docs_in_private_items
)]

use raw_window_handle::{
    DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle, RawDisplayHandle,
    RawWindowHandle, WindowHandle,
};
use std::sync::Arc;

/// A window system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Win32,
    Xlib,
    Xcb,
    Wayland,
}

impl Kind {
    /// Those this session can open a window on.
    pub fn available() -> Vec<Self> {
        [Self::Win32, Self::Xlib, Self::Xcb, Self::Wayland]
            .into_iter()
            .filter(|kind| match kind {
                Self::Win32 => cfg!(windows),
                Self::Xlib | Self::Xcb => {
                    cfg!(target_os = "linux") && std::env::var_os("DISPLAY").is_some()
                }
                Self::Wayland => {
                    cfg!(target_os = "linux") && std::env::var_os("WAYLAND_DISPLAY").is_some()
                }
            })
            .collect()
    }

    /// Whether the window system knows the window's size, or takes that of the swapchain.
    pub fn sized(self) -> bool {
        self != Self::Wayland
    }
}

pub struct Window {
    pub kind: Kind,
    raw: system::Raw,
    display: RawDisplayHandle,
    window: RawWindowHandle,
}

// SAFETY: the handles are addresses and ids. The tests open, use and drop a window on one
// thread; the drivers that get them serialize their own use (`XInitThreads` for Xlib).
unsafe impl Send for Window {}
// SAFETY: as above.
unsafe impl Sync for Window {}

impl Window {
    /// A visible window with a client area of `width` by `height`.
    pub fn open(kind: Kind, width: u32, height: u32) -> Option<Arc<Self>> {
        let (raw, display, window) = system::open(kind, width, height)?;
        let window = Arc::new(Self {
            kind,
            raw,
            display,
            window,
        });
        window.pump();
        Some(window)
    }
    /// Resize the client area. Wayland surfaces have no size of their own.
    pub fn resize(&self, width: u32, height: u32) {
        self.raw.resize(width, height);
        self.pump();
    }
    /// Minimize or restore, where a window can be minimized without a window manager.
    pub fn minimize(&self, on: bool) -> bool {
        let done = self.raw.minimize(on);
        self.pump();
        done
    }
    /// Handle waiting events.
    pub fn pump(&self) {
        self.raw.pump();
    }
    /// Destroy the window under everything that uses it. Not on Wayland.
    pub fn destroy(&self) {
        self.raw.destroy();
        self.pump();
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        self.raw.destroy();
        self.raw.close();
    }
}

impl HasWindowHandle for Window {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        // SAFETY: the window lives as long as this object, which the surface keeps, unless a
        // test destroys it on purpose.
        Ok(unsafe { WindowHandle::borrow_raw(self.window) })
    }
}

impl HasDisplayHandle for Window {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        // SAFETY: the connection is closed when this object drops.
        Ok(unsafe { DisplayHandle::borrow_raw(self.display) })
    }
}

#[cfg(windows)]
mod system {
    use super::*;
    use raw_window_handle::{Win32WindowHandle, WindowsDisplayHandle};
    use std::{ffi::c_void, num::NonZeroIsize};

    #[repr(C)]
    #[derive(Default)]
    struct Msg {
        hwnd: isize,
        message: u32,
        wparam: usize,
        lparam: isize,
        time: u32,
        pt: [i32; 2],
    }

    #[link(name = "user32")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> isize;
        fn CreateWindowExW(
            ex: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            parent: isize,
            menu: isize,
            instance: isize,
            param: *const c_void,
        ) -> isize;
        fn DestroyWindow(hwnd: isize) -> i32;
        fn ShowWindow(hwnd: isize, cmd: i32) -> i32;
        fn SetWindowPos(
            hwnd: isize,
            after: isize,
            x: i32,
            y: i32,
            w: i32,
            h: i32,
            flags: u32,
        ) -> i32;
        fn PeekMessageW(msg: *mut Msg, hwnd: isize, min: u32, max: u32, remove: u32) -> i32;
        fn DispatchMessageW(msg: *const Msg) -> isize;
    }

    pub struct Raw(isize);

    /// A borderless window of the system's STATIC class, so its client area is all of it.
    pub fn open(
        kind: Kind,
        width: u32,
        height: u32,
    ) -> Option<(Raw, RawDisplayHandle, RawWindowHandle)> {
        const POPUP_VISIBLE_MINIMIZEBOX: u32 = 0x9002_0000;
        if kind != Kind::Win32 {
            return None;
        }
        let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
        let (class, title) = (wide("STATIC"), wide("pragma_rhi window"));
        let (width, height) = (width.try_into().ok()?, height.try_into().ok()?);
        // SAFETY: valid NUL terminated strings live through the calls, a null module name
        // asks for this process, the window belongs to the calling thread.
        let (instance, hwnd) = unsafe {
            let instance = GetModuleHandleW(std::ptr::null());
            let hwnd = CreateWindowExW(
                0,
                class.as_ptr(),
                title.as_ptr(),
                POPUP_VISIBLE_MINIMIZEBOX,
                100,
                100,
                width,
                height,
                0,
                0,
                instance,
                std::ptr::null(),
            );
            (instance, hwnd)
        };
        let mut handle = Win32WindowHandle::new(NonZeroIsize::new(hwnd)?);
        handle.hinstance = NonZeroIsize::new(instance);
        Some((
            Raw(hwnd),
            RawDisplayHandle::Windows(WindowsDisplayHandle::new()),
            RawWindowHandle::Win32(handle),
        ))
    }

    impl Raw {
        pub fn resize(&self, width: u32, height: u32) {
            const NOMOVE_NOZORDER: u32 = 6;
            let (w, h) = (width as i32, height as i32);
            // SAFETY: a valid or already destroyed handle, no pointers.
            unsafe { SetWindowPos(self.0, 0, 0, 0, w, h, NOMOVE_NOZORDER) };
        }
        pub fn minimize(&self, on: bool) -> bool {
            // SAFETY: as above; SW_MINIMIZE or SW_RESTORE.
            unsafe { ShowWindow(self.0, if on { 6 } else { 9 }) };
            true
        }
        pub fn pump(&self) {
            let mut m = Msg::default();
            // SAFETY: exclusive message storage; messages of this thread only, PM_REMOVE.
            unsafe {
                while PeekMessageW(&mut m, 0, 0, 0, 1) != 0 {
                    DispatchMessageW(&m);
                }
            }
        }
        pub fn destroy(&self) {
            // SAFETY: the handle came from CreateWindowExW; a repeated destroy only fails.
            unsafe { DestroyWindow(self.0) };
        }
        pub fn close(&self) {}
    }
}

#[cfg(target_os = "linux")]
mod system {
    use super::*;
    use raw_window_handle::{
        WaylandDisplayHandle, WaylandWindowHandle, XcbDisplayHandle, XcbWindowHandle,
        XlibDisplayHandle, XlibWindowHandle,
    };
    use std::cell::Cell;
    use std::ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void};
    use std::num::NonZeroU32;
    use std::ptr::{NonNull, null, null_mut};

    type Ptr = *mut c_void;

    unsafe extern "C" {
        fn dlopen(name: *const c_char, flags: c_int) -> Ptr;
        fn dlsym(library: Ptr, name: *const c_char) -> Ptr;
    }

    /// The function or object `name` of a library, which stays loaded.
    fn symbol<T: Copy>(library: &CStr, name: &CStr) -> Option<T> {
        const LAZY: c_int = 1;
        assert_eq!(size_of::<T>(), size_of::<Ptr>());
        // SAFETY: NUL terminated strings; the platform's own display libraries.
        let found = unsafe {
            let library = dlopen(library.as_ptr(), LAZY);
            if library.is_null() {
                return None;
            }
            dlsym(library, name.as_ptr())
        };
        // SAFETY: a non-null address of pointer size; every caller below names the C type
        // of the symbol it asks for.
        (!found.is_null()).then(|| unsafe { std::mem::transmute_copy(&found) })
    }

    const X11: &CStr = c"libX11.so.6";
    const XCB: &CStr = c"libxcb.so.1";
    const WAYLAND: &CStr = c"libwayland-client.so.0";

    pub struct Raw {
        kind: Kind,
        connection: Ptr,
        /// The X11 id or the address of the Wayland surface; zero once destroyed.
        window: Cell<usize>,
    }

    pub fn open(
        kind: Kind,
        width: u32,
        height: u32,
    ) -> Option<(Raw, RawDisplayHandle, RawWindowHandle)> {
        let (connection, window, display, handle) = match kind {
            Kind::Win32 => return None,
            Kind::Xlib => {
                let (display, window) = xlib(width, height)?;
                (
                    display.as_ptr(),
                    window as usize,
                    RawDisplayHandle::Xlib(XlibDisplayHandle::new(Some(display), 0)),
                    RawWindowHandle::Xlib(XlibWindowHandle::new(window)),
                )
            }
            Kind::Xcb => {
                let (connection, window) = xcb(width, height)?;
                (
                    connection.as_ptr(),
                    window.get() as usize,
                    RawDisplayHandle::Xcb(XcbDisplayHandle::new(Some(connection), 0)),
                    RawWindowHandle::Xcb(XcbWindowHandle::new(window)),
                )
            }
            Kind::Wayland => {
                let (display, surface) = wayland()?;
                (
                    display.as_ptr(),
                    surface.as_ptr() as usize,
                    RawDisplayHandle::Wayland(WaylandDisplayHandle::new(display)),
                    RawWindowHandle::Wayland(WaylandWindowHandle::new(surface)),
                )
            }
        };
        let window = Cell::new(window);
        Some((
            Raw {
                kind,
                connection,
                window,
            },
            display,
            handle,
        ))
    }

    fn xlib(width: u32, height: u32) -> Option<(NonNull<c_void>, c_ulong)> {
        type Handler = extern "C" fn(Ptr, Ptr) -> c_int;
        /// Tests destroy windows under the driver; the default handler ends the process.
        extern "C" fn ignore(_: Ptr, _: Ptr) -> c_int {
            0
        }
        let threads: unsafe extern "C" fn() -> c_int = symbol(X11, c"XInitThreads")?;
        let handler: unsafe extern "C" fn(Handler) -> Ptr = symbol(X11, c"XSetErrorHandler")?;
        let connect: unsafe extern "C" fn(*const c_char) -> Ptr = symbol(X11, c"XOpenDisplay")?;
        let root: unsafe extern "C" fn(Ptr) -> c_ulong = symbol(X11, c"XDefaultRootWindow")?;
        #[allow(clippy::type_complexity)]
        let create: unsafe extern "C" fn(
            Ptr,
            c_ulong,
            c_int,
            c_int,
            c_uint,
            c_uint,
            c_uint,
            c_ulong,
            c_ulong,
        ) -> c_ulong = symbol(X11, c"XCreateSimpleWindow")?;
        let map: unsafe extern "C" fn(Ptr, c_ulong) -> c_int = symbol(X11, c"XMapWindow")?;
        // SAFETY: Xlib's own signatures. Threads are initialized before the first connection,
        // which is checked before its use; the window is a child of its root.
        unsafe {
            threads();
            handler(ignore);
            let display = NonNull::new(connect(null()))?;
            let d = display.as_ptr();
            let window = create(d, root(d), 0, 0, width, height, 0, 0, 0);
            map(d, window);
            Some((display, window))
        }
    }

    fn xcb(width: u32, height: u32) -> Option<(NonNull<c_void>, NonZeroU32)> {
        #[repr(C)]
        struct Screens {
            /// The first word of a screen is its root window.
            first: *const u32,
            rem: c_int,
            index: c_int,
        }
        let connect: unsafe extern "C" fn(*const c_char, *mut c_int) -> Ptr =
            symbol(XCB, c"xcb_connect")?;
        let failed: unsafe extern "C" fn(Ptr) -> c_int = symbol(XCB, c"xcb_connection_has_error")?;
        let setup: unsafe extern "C" fn(Ptr) -> *const c_void = symbol(XCB, c"xcb_get_setup")?;
        let screens: unsafe extern "C" fn(*const c_void) -> Screens =
            symbol(XCB, c"xcb_setup_roots_iterator")?;
        let id: unsafe extern "C" fn(Ptr) -> u32 = symbol(XCB, c"xcb_generate_id")?;
        #[allow(clippy::type_complexity)]
        let create: unsafe extern "C" fn(
            Ptr,
            u8,
            u32,
            u32,
            i16,
            i16,
            u16,
            u16,
            u16,
            u16,
            u32,
            u32,
            *const c_void,
        ) -> c_uint = symbol(XCB, c"xcb_create_window")?;
        let map: unsafe extern "C" fn(Ptr, u32) -> c_uint = symbol(XCB, c"xcb_map_window")?;
        let (width, height) = (width.try_into().ok()?, height.try_into().ok()?);
        // SAFETY: xcb's own signatures. The connection is checked before its use, the setup
        // has at least one screen, depth and visual are the parent's.
        unsafe {
            let connection = NonNull::new(connect(null(), null_mut()))?;
            let c = connection.as_ptr();
            if failed(c) != 0 {
                return None;
            }
            let root = *screens(setup(c)).first;
            let window = id(c);
            create(c, 0, window, root, 0, 0, width, height, 0, 1, 0, 0, null());
            map(c, window);
            Some((connection, NonZeroU32::new(window)?))
        }
    }

    /// `wl_proxy_marshal_flags`: proxy, opcode, interface, version, flags, arguments.
    type Marshal = unsafe extern "C" fn(Ptr, u32, *const c_void, u32, u32, ...) -> Ptr;

    /// `struct wl_message`: a request or event of a protocol.
    #[repr(C)]
    struct Message(*const c_char, *const c_char, *const *const c_void);

    /// `struct wl_interface`.
    #[repr(C)]
    struct Interface {
        name: *const c_char,
        version: c_int,
        requests: c_int,
        request: *const Message,
        events: c_int,
        event: *const Message,
    }

    /// An interface of the xdg-shell protocol, which libwayland does not carry: the names and
    /// signatures of its requests and events up to the last one used here. Lives forever.
    fn interface(
        name: &'static CStr,
        requests: &[(&'static CStr, &'static CStr)],
        events: &[(&'static CStr, &'static CStr)],
    ) -> *const c_void {
        /// The interfaces of object arguments, which only a debug print would look at.
        const TYPES: &[usize; 4] = &[0; 4];
        let messages = |list: &[(&'static CStr, &'static CStr)]| {
            let list = list.iter();
            let list = list.map(|(n, s)| Message(n.as_ptr(), s.as_ptr(), TYPES.as_ptr().cast()));
            Box::leak(list.collect::<Box<[_]>>())
        };
        let (request, event) = (messages(requests), messages(events));
        let made = Box::new(Interface {
            name: name.as_ptr(),
            version: 1,
            requests: request.len() as c_int,
            request: request.as_ptr(),
            events: event.len() as c_int,
            event: event.as_ptr(),
        });
        std::ptr::from_ref(Box::leak(made)).cast()
    }

    /// The names of the globals a compositor announced.
    #[derive(Default)]
    struct Globals {
        compositor: Cell<u32>,
        shell: Cell<u32>,
    }

    /// A surface with the role of a toplevel, or its frames would never be shown and a
    /// swapchain that waits for the display would wait forever.
    fn wayland() -> Option<(NonNull<c_void>, NonNull<c_void>)> {
        type Function = *const c_void;
        extern "C" fn global(data: Ptr, _: Ptr, name: u32, interface: *const c_char, _: u32) {
            // SAFETY: the compositor's NUL terminated string, and the globals `wayland`
            // passed, which outlive the roundtrip that calls this.
            let (interface, globals) =
                unsafe { (CStr::from_ptr(interface), &*data.cast::<Globals>()) };
            if interface == c"wl_compositor" {
                globals.compositor.set(name);
            } else if interface == c"xdg_wm_base" {
                globals.shell.set(name);
            }
        }
        extern "C" fn removed(_: Ptr, _: Ptr, _: u32) {}
        /// `xdg_wm_base.ping` and `xdg_surface.configure`: answered with the serial, by the
        /// request whose number is the listener's data.
        extern "C" fn answer(request: Ptr, proxy: Ptr, serial: u32) {
            if let Some(marshal) = symbol::<Marshal>(WAYLAND, c"wl_proxy_marshal_flags") {
                // SAFETY: the live proxy of the event; pong and ack_configure take a serial.
                unsafe { marshal(proxy, request as usize as u32, null(), 1, 0, serial) };
            }
        }
        let connect: unsafe extern "C" fn(*const c_char) -> Ptr =
            symbol(WAYLAND, c"wl_display_connect")?;
        let listen: unsafe extern "C" fn(Ptr, *const Function, Ptr) -> c_int =
            symbol(WAYLAND, c"wl_proxy_add_listener")?;
        let roundtrip: unsafe extern "C" fn(Ptr) -> c_int =
            symbol(WAYLAND, c"wl_display_roundtrip")?;
        let marshal: Marshal = symbol(WAYLAND, c"wl_proxy_marshal_flags")?;
        let registry: *const c_void = symbol(WAYLAND, c"wl_registry_interface")?;
        let compositor: *const c_void = symbol(WAYLAND, c"wl_compositor_interface")?;
        let surface: *const c_void = symbol(WAYLAND, c"wl_surface_interface")?;
        let shell = interface(
            c"xdg_wm_base",
            &[
                (c"destroy", c""),
                (c"create_positioner", c"n"),
                (c"get_xdg_surface", c"no"),
                (c"pong", c"u"),
            ],
            &[(c"ping", c"u")],
        );
        let shell_surface = interface(
            c"xdg_surface",
            &[
                (c"destroy", c""),
                (c"get_toplevel", c"n"),
                (c"get_popup", c"n?oo"),
                (c"set_window_geometry", c"iiii"),
                (c"ack_configure", c"u"),
            ],
            &[(c"configure", c"u")],
        );
        let toplevel = interface(
            c"xdg_toplevel",
            &[(c"destroy", c"")],
            &[(c"configure", c"iia"), (c"close", c"")],
        );
        // Listeners outlive their proxies, which live until the connection ends.
        let listener = |functions: Vec<Function>| functions.leak().as_ptr();
        let on_global = listener(vec![global as Function, removed as Function]);
        let on_answer = listener(vec![answer as Function]);
        let globals = Globals::default();
        let none: Ptr = null_mut();
        // SAFETY: libwayland's own signatures and the requests of the two protocols as their
        // generated headers inline them: wl_display.get_registry (1), wl_registry.bind (0)
        // with announced names, wl_compositor.create_surface (0),
        // xdg_wm_base.get_xdg_surface (2), xdg_surface.get_toplevel (1) and
        // wl_surface.commit (6). Every proxy is checked before its use.
        unsafe {
            let display = NonNull::new(connect(null()))?;
            let d = display.as_ptr();
            let names = NonNull::new(marshal(d, 1, registry, 1, 0, none))?.as_ptr();
            listen(names, on_global, (&raw const globals).cast_mut().cast());
            roundtrip(d);
            let bind = |name: u32, interface, text: &CStr| {
                let text = text.as_ptr();
                let proxy = marshal(names, 0, interface, 1, 0, name, text, 1u32, none);
                (name != 0).then_some(proxy).and_then(NonNull::new)
            };
            let compositor = bind(globals.compositor.get(), compositor, c"wl_compositor")?;
            let base = bind(globals.shell.get(), shell, c"xdg_wm_base")?.as_ptr();
            listen(base, on_answer, 3usize as Ptr);
            let made = NonNull::new(marshal(compositor.as_ptr(), 0, surface, 1, 0, none))?;
            let role = marshal(base, 2, shell_surface, 1, 0, none, made.as_ptr());
            let role = NonNull::new(role)?.as_ptr();
            listen(role, on_answer, 4usize as Ptr);
            NonNull::new(marshal(role, 1, toplevel, 1, 0, none))?;
            marshal(made.as_ptr(), 6, null(), 1, 0);
            roundtrip(d);
            Some((display, made))
        }
    }

    impl Raw {
        pub fn resize(&self, width: u32, height: u32) {
            const WIDTH_HEIGHT: u16 = 4 | 8;
            let (c, window) = (self.connection, self.window.get());
            // SAFETY: the libraries' own signatures, the open connection and its window, or
            // an id the server no longer knows, which it only reports.
            unsafe {
                match self.kind {
                    Kind::Xlib => {
                        let resize: unsafe extern "C" fn(Ptr, c_ulong, c_uint, c_uint) -> c_int =
                            symbol(X11, c"XResizeWindow").expect("Xlib");
                        resize(c, window as c_ulong, width, height);
                    }
                    Kind::Xcb => {
                        let set: unsafe extern "C" fn(Ptr, u32, u16, *const u32) -> c_uint =
                            symbol(XCB, c"xcb_configure_window").expect("xcb");
                        set(c, window as u32, WIDTH_HEIGHT, [width, height].as_ptr());
                    }
                    _ => {}
                }
            }
        }
        pub fn minimize(&self, _: bool) -> bool {
            false
        }
        /// Everything sent so far has been handled by the server.
        pub fn pump(&self) {
            let c = self.connection;
            // SAFETY: as above; the reply of xcb is freed as its documentation asks.
            unsafe {
                match self.kind {
                    Kind::Xlib => {
                        let sync: unsafe extern "C" fn(Ptr, c_int) -> c_int =
                            symbol(X11, c"XSync").expect("Xlib");
                        sync(c, 1);
                    }
                    Kind::Xcb => {
                        let ask: unsafe extern "C" fn(Ptr) -> c_uint =
                            symbol(XCB, c"xcb_get_input_focus").expect("xcb");
                        let reply: unsafe extern "C" fn(Ptr, c_uint, Ptr) -> Ptr =
                            symbol(XCB, c"xcb_get_input_focus_reply").expect("xcb");
                        let free: unsafe extern "C" fn(Ptr) =
                            symbol(c"libc.so.6", c"free").expect("libc");
                        free(reply(c, ask(c), null_mut()));
                    }
                    _ => {
                        let roundtrip: unsafe extern "C" fn(Ptr) -> c_int =
                            symbol(WAYLAND, c"wl_display_roundtrip").expect("libwayland");
                        roundtrip(c);
                    }
                }
            }
        }
        pub fn destroy(&self) {
            let (c, window) = (self.connection, self.window.replace(0));
            if window == 0 {
                return;
            }
            // SAFETY: as above, once per window.
            unsafe {
                match self.kind {
                    Kind::Xlib => {
                        let destroy: unsafe extern "C" fn(Ptr, c_ulong) -> c_int =
                            symbol(X11, c"XDestroyWindow").expect("Xlib");
                        destroy(c, window as c_ulong);
                    }
                    Kind::Xcb => {
                        let destroy: unsafe extern "C" fn(Ptr, u32) -> c_uint =
                            symbol(XCB, c"xcb_destroy_window").expect("xcb");
                        destroy(c, window as u32);
                    }
                    // Goes with the connection: its role objects would have to go first.
                    _ => {}
                }
            }
        }
        /// Ends the connection.
        pub fn close(&self) {
            let (library, name) = match self.kind {
                Kind::Xlib => (X11, c"XCloseDisplay"),
                Kind::Xcb => (XCB, c"xcb_disconnect"),
                _ => (WAYLAND, c"wl_display_disconnect"),
            };
            let close: unsafe extern "C" fn(Ptr) = symbol(library, name).expect("loaded above");
            // SAFETY: the last use of the connection; an ignored result is harmless.
            unsafe { close(self.connection) };
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
mod system {
    use super::*;

    pub struct Raw;

    pub fn open(_: Kind, _: u32, _: u32) -> Option<(Raw, RawDisplayHandle, RawWindowHandle)> {
        None
    }

    impl Raw {
        pub fn resize(&self, _: u32, _: u32) {}
        pub fn minimize(&self, _: bool) -> bool {
            false
        }
        pub fn pump(&self) {}
        pub fn destroy(&self) {}
        pub fn close(&self) {}
    }
}
