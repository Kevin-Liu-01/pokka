//! Minimal zero-dependency dynamic CUDA Driver API wrapper (`libcuda.so.1` / `nvcuda.dll`).
//!
//! No compile-time CUDA Toolkit and no runtime NVRTC/cuBLAS/cudart dependency:
//! loads the NVIDIA driver library at runtime and JIT-compiles embedded PTX.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ops::Range;
use std::ptr;
use std::sync::{Arc, OnceLock};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUgraph = *mut c_void;
pub type CUgraphExec = *mut c_void;
pub type CUdeviceptr = u64;

const CUDA_SUCCESS: CUresult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DEFAULT: c_uint = 0;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

#[inline]
pub(crate) fn as_bytes<T: Copy>(slice: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

#[cfg(test)]
#[inline]
pub(crate) fn as_bytes_mut<T: Copy>(slice: &mut [T]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(
            slice.as_mut_ptr().cast::<u8>(),
            std::mem::size_of_val(slice),
        )
    }
}

#[cfg(unix)]
mod dynlib {
    use std::ffi::{c_char, c_int, c_void, CStr};

    const RTLD_LAZY: c_int = 1;
    const RTLD_LOCAL: c_int = 0;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cuda() -> Result<*mut c_void, String> {
        for name in [c"libcuda.so.1", c"libcuda.so"] {
            let h = dlopen(name.as_ptr(), RTLD_LAZY | RTLD_LOCAL);
            if !h.is_null() {
                return Ok(h);
            }
        }
        Err("NVIDIA CUDA driver (libcuda.so.1) not found".into())
    }

    pub unsafe fn sym(handle: *mut c_void, name: &CStr) -> *mut c_void {
        dlsym(handle, name.as_ptr())
    }
}

#[cfg(windows)]
mod dynlib {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn GetProcAddress(hModule: *mut c_void, lpProcName: *const c_char) -> *mut c_void;
    }

    pub unsafe fn open_cuda() -> Result<*mut c_void, String> {
        let h = LoadLibraryA(c"nvcuda.dll".as_ptr());
        if h.is_null() {
            return Err("NVIDIA CUDA driver (nvcuda.dll) not found".into());
        }
        Ok(h)
    }

    pub unsafe fn sym(handle: *mut c_void, name: &CStr) -> *mut c_void {
        GetProcAddress(handle, name.as_ptr())
    }
}

unsafe fn load_opt<T: Copy>(lib: *mut c_void, names: &[&CStr]) -> Option<T> {
    for name in names {
        let p = dynlib::sym(lib, name);
        if !p.is_null() {
            return Some(std::mem::transmute_copy(&p));
        }
    }
    None
}

unsafe fn load_req<T: Copy>(lib: *mut c_void, names: &[&CStr]) -> Result<T, String> {
    load_opt(lib, names).ok_or_else(|| format!("missing CUDA driver symbol {:?}", names[0]))
}

macro_rules! define_cuda_api {
    (
        required { $($rname:ident : ($($rarg:ty),*) -> $rret:ty = [$($rsym:expr),+];)* }
        optional { $($oname:ident : ($($oarg:ty),*) -> $oret:ty = [$($osym:expr),+];)* }
    ) => {
        pub(crate) struct CudaApi {
            _lib: *mut c_void,
            $($rname: unsafe extern "C" fn($($rarg),*) -> $rret,)*
            $($oname: Option<unsafe extern "C" fn($($oarg),*) -> $oret>,)*
        }

        impl CudaApi {
            unsafe fn load() -> Result<Self, String> {
                let lib = dynlib::open_cuda()?;
                let api = Self {
                    _lib: lib,
                    $($rname: load_req(lib, &[$($rsym),+])?,)*
                    $($oname: load_opt(lib, &[$($osym),+]),)*
                };
                api.check((api.cuInit)(0), "cuInit")?;
                Ok(api)
            }
        }
    };
}

define_cuda_api! {
    required {
        cuInit: (c_uint) -> CUresult = [c"cuInit"];
        cuDeviceGetCount: (*mut c_int) -> CUresult = [c"cuDeviceGetCount"];
        cuDeviceGet: (*mut CUdevice, c_int) -> CUresult = [c"cuDeviceGet"];
        cuDeviceGetName: (*mut c_char, c_int, CUdevice) -> CUresult = [c"cuDeviceGetName"];
        cuDeviceGetAttribute: (*mut c_int, c_int, CUdevice) -> CUresult = [c"cuDeviceGetAttribute"];
        cuDevicePrimaryCtxRetain: (*mut CUcontext, CUdevice) -> CUresult = [c"cuDevicePrimaryCtxRetain"];
        cuDevicePrimaryCtxRelease: (CUdevice) -> CUresult = [c"cuDevicePrimaryCtxRelease_v2", c"cuDevicePrimaryCtxRelease"];
        cuCtxSetCurrent: (CUcontext) -> CUresult = [c"cuCtxSetCurrent"];
        cuModuleLoadDataEx: (*mut CUmodule, *const c_void, c_uint, *mut c_uint, *mut *mut c_void) -> CUresult = [c"cuModuleLoadDataEx"];
        cuModuleUnload: (CUmodule) -> CUresult = [c"cuModuleUnload"];
        cuModuleGetFunction: (*mut CUfunction, CUmodule, *const c_char) -> CUresult = [c"cuModuleGetFunction"];
        cuMemAlloc: (*mut CUdeviceptr, usize) -> CUresult = [c"cuMemAlloc_v2", c"cuMemAlloc"];
        cuMemFree: (CUdeviceptr) -> CUresult = [c"cuMemFree_v2", c"cuMemFree"];
        cuMemAllocHost: (*mut *mut c_void, usize) -> CUresult = [c"cuMemAllocHost_v2", c"cuMemAllocHost"];
        cuMemFreeHost: (*mut c_void) -> CUresult = [c"cuMemFreeHost"];
        cuMemcpyHtoD: (CUdeviceptr, *const c_void, usize) -> CUresult = [c"cuMemcpyHtoD_v2", c"cuMemcpyHtoD"];
        cuMemcpyHtoDAsync: (CUdeviceptr, *const c_void, usize, CUstream) -> CUresult = [c"cuMemcpyHtoDAsync_v2", c"cuMemcpyHtoDAsync"];
        cuMemcpyDtoHAsync: (*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult = [c"cuMemcpyDtoHAsync_v2", c"cuMemcpyDtoHAsync"];
        cuStreamCreate: (*mut CUstream, c_uint) -> CUresult = [c"cuStreamCreate"];
        cuStreamDestroy: (CUstream) -> CUresult = [c"cuStreamDestroy_v2", c"cuStreamDestroy"];
        cuStreamSynchronize: (CUstream) -> CUresult = [c"cuStreamSynchronize"];
        cuEventCreate: (*mut CUevent, c_uint) -> CUresult = [c"cuEventCreate"];
        cuEventDestroy: (CUevent) -> CUresult = [c"cuEventDestroy_v2", c"cuEventDestroy"];
        cuEventRecord: (CUevent, CUstream) -> CUresult = [c"cuEventRecord"];
        cuEventSynchronize: (CUevent) -> CUresult = [c"cuEventSynchronize"];
        cuEventElapsedTime: (*mut f32, CUevent, CUevent) -> CUresult = [c"cuEventElapsedTime"];
        cuStreamWaitEvent: (CUstream, CUevent, c_uint) -> CUresult = [c"cuStreamWaitEvent"];
        cuLaunchKernel: (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void) -> CUresult = [c"cuLaunchKernel"];
    }
    optional {
        cuStreamBeginCapture: (CUstream, c_uint) -> CUresult = [c"cuStreamBeginCapture_v2", c"cuStreamBeginCapture"];
        cuStreamEndCapture: (CUstream, *mut CUgraph) -> CUresult = [c"cuStreamEndCapture"];
        cuGraphInstantiateWithFlags: (*mut CUgraphExec, CUgraph, u64) -> CUresult = [c"cuGraphInstantiateWithFlags"];
        cuGraphInstantiateV2: (*mut CUgraphExec, CUgraph, *mut c_void, *mut c_char, usize) -> CUresult = [c"cuGraphInstantiate_v2", c"cuGraphInstantiate"];
        cuGraphLaunch: (CUgraphExec, CUstream) -> CUresult = [c"cuGraphLaunch"];
        cuGraphExecDestroy: (CUgraphExec) -> CUresult = [c"cuGraphExecDestroy"];
        cuGraphDestroy: (CUgraph) -> CUresult = [c"cuGraphDestroy"];
        cuGetErrorName: (CUresult, *mut *const c_char) -> CUresult = [c"cuGetErrorName"];
        cuGetErrorString: (CUresult, *mut *const c_char) -> CUresult = [c"cuGetErrorString"];
    }
}

// SAFETY: CUDA Driver API function pointers are process-global and thread-safe.
unsafe impl Send for CudaApi {}
unsafe impl Sync for CudaApi {}

static CUDA_API: OnceLock<Result<CudaApi, String>> = OnceLock::new();

impl CudaApi {
    pub fn global() -> Result<&'static Self, String> {
        CUDA_API
            .get_or_init(|| unsafe { Self::load() })
            .as_ref()
            .map_err(Clone::clone)
    }

    pub fn check(&self, err: CUresult, op: &str) -> Result<(), String> {
        if err == CUDA_SUCCESS {
            return Ok(());
        }
        let query = |f: Option<unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult>| {
            let mut p: *const c_char = ptr::null();
            unsafe {
                if f.is_some_and(|func| func(err, &mut p) == CUDA_SUCCESS) && !p.is_null() {
                    return CStr::from_ptr(p).to_string_lossy().into_owned();
                }
            }
            String::new()
        };
        let name = query(self.cuGetErrorName);
        let desc = query(self.cuGetErrorString);
        if name.is_empty() {
            Err(format!("CUDA error {err} in {op}"))
        } else {
            Err(format!("CUDA error {name} ({err}) in {op}: {desc}"))
        }
    }

    pub fn supports_graphs(&self) -> bool {
        self.cuStreamBeginCapture.is_some()
            && self.cuStreamEndCapture.is_some()
            && (self.cuGraphInstantiateWithFlags.is_some() || self.cuGraphInstantiateV2.is_some())
            && self.cuGraphLaunch.is_some()
            && self.cuGraphExecDestroy.is_some()
            && self.cuGraphDestroy.is_some()
    }
}

pub(crate) struct CudaContext {
    pub(crate) api: &'static CudaApi,
    device: CUdevice,
    ctx: CUcontext,
    pub(crate) device_name: String,
}

unsafe impl Send for CudaContext {}
unsafe impl Sync for CudaContext {}

impl CudaContext {
    pub fn new(device_ordinal: i32) -> Result<Arc<Self>, String> {
        let api = CudaApi::global()?;
        unsafe {
            let mut count: c_int = 0;
            api.check((api.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            if count <= 0 {
                return Err("no NVIDIA CUDA devices available".into());
            }
            let mut device: CUdevice = 0;
            api.check(
                (api.cuDeviceGet)(&mut device, if device_ordinal < count { device_ordinal } else { 0 }),
                "cuDeviceGet",
            )?;

            let mut major: c_int = 0;
            let mut minor: c_int = 0;
            api.check(
                (api.cuDeviceGetAttribute)(&mut major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device),
                "cuDeviceGetAttribute(MAJOR)",
            )?;
            api.check(
                (api.cuDeviceGetAttribute)(&mut minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device),
                "cuDeviceGetAttribute(MINOR)",
            )?;
            if (major, minor) < (7, 5) {
                return Err(format!(
                    "CUDA GPU compute capability {major}.{minor} < 7.5 (Turing or newer required)"
                ));
            }

            let mut name_buf = [0u8; 256];
            api.check(
                (api.cuDeviceGetName)(
                    name_buf.as_mut_ptr().cast::<c_char>(),
                    name_buf.len() as c_int,
                    device,
                ),
                "cuDeviceGetName",
            )?;
            let nul = name_buf.iter().position(|&b| b == 0).unwrap_or(name_buf.len());
            let device_name = String::from_utf8_lossy(&name_buf[..nul]).into_owned();

            let mut ctx: CUcontext = ptr::null_mut();
            api.check((api.cuDevicePrimaryCtxRetain)(&mut ctx, device), "cuDevicePrimaryCtxRetain")?;
            api.check((api.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;

            Ok(Arc::new(Self {
                api,
                device,
                ctx,
                device_name,
            }))
        }
    }

    #[inline]
    pub fn make_current(&self) -> Result<(), String> {
        unsafe { self.api.check((self.api.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent") }
    }
}

impl Drop for CudaContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.api.cuDevicePrimaryCtxRelease)(self.device);
        }
    }
}

pub(crate) struct CudaModule {
    ctx: Arc<CudaContext>,
    module: CUmodule,
}

unsafe impl Send for CudaModule {}
unsafe impl Sync for CudaModule {}

impl CudaModule {
    pub fn load_ptx(ctx: &Arc<CudaContext>, ptx_cstr: &[u8]) -> Result<Self, String> {
        ctx.make_current()?;
        let mut module: CUmodule = ptr::null_mut();
        let mut err_buf = vec![0u8; 16 * 1024];
        let mut options = [CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut values: [*mut c_void; 2] = [err_buf.as_mut_ptr().cast(), err_buf.len() as *mut c_void];
        let owned;
        let ptx_ptr = if ptx_cstr.last() == Some(&0) {
            ptx_cstr.as_ptr()
        } else {
            owned = [ptx_cstr, &[0u8]].concat();
            owned.as_ptr()
        };
        let res = unsafe {
            (ctx.api.cuModuleLoadDataEx)(
                &mut module,
                ptx_ptr.cast(),
                options.len() as c_uint,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if res != CUDA_SUCCESS {
            let err_size = (values[1] as usize).min(err_buf.len());
            let nul = err_buf[..err_size].iter().position(|&b| b == 0).unwrap_or(err_size);
            let log = String::from_utf8_lossy(&err_buf[..nul]);
            let base = ctx.api.check(res, "cuModuleLoadDataEx").unwrap_err();
            return Err(if log.is_empty() { base } else { format!("{base}\nJIT log:\n{log}") });
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            module,
        })
    }

    pub fn function(&self, name: &str) -> Result<CudaFunction, String> {
        self.ctx.make_current()?;
        let cname = CString::new(name).map_err(|e| format!("invalid kernel name: {e}"))?;
        let mut func: CUfunction = ptr::null_mut();
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuModuleGetFunction)(&mut func, self.module, cname.as_ptr()),
                name,
            )?;
        }
        Ok(CudaFunction(func))
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        unsafe {
            let _ = (self.ctx.api.cuModuleUnload)(self.module);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CudaFunction(pub(crate) CUfunction);
unsafe impl Send for CudaFunction {}
unsafe impl Sync for CudaFunction {}

pub(crate) struct DeviceBuffer {
    ctx: Arc<CudaContext>,
    pub(crate) ptr: CUdeviceptr,
    pub(crate) bytes: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(ctx: &Arc<CudaContext>, bytes: usize) -> Result<Self, String> {
        let alloc_bytes = bytes.max(16);
        let mut ptr: CUdeviceptr = 0;
        unsafe {
            ctx.api.check((ctx.api.cuMemAlloc)(&mut ptr, alloc_bytes), "cuMemAlloc")?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            ptr,
            bytes: alloc_bytes,
        })
    }

    pub fn from_bytes(ctx: &Arc<CudaContext>, data: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc(ctx, data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn copy_from_host(&self, data: &[u8]) -> Result<(), String> {
        debug_assert!(data.len() <= self.bytes);
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyHtoD)(self.ptr, data.as_ptr().cast(), data.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    pub fn copy_from_host_async(&self, data: &[u8], stream: &CudaStream) -> Result<(), String> {
        self.copy_from_host_offset_async(0, data, stream)
    }

    pub fn copy_from_host_offset_async(
        &self,
        byte_offset: usize,
        data: &[u8],
        stream: &CudaStream,
    ) -> Result<(), String> {
        debug_assert!(byte_offset + data.len() <= self.bytes);
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyHtoDAsync)(
                    self.ptr + byte_offset as u64,
                    data.as_ptr().cast(),
                    data.len(),
                    stream.raw,
                ),
                "cuMemcpyHtoDAsync",
            )
        }
    }

    pub fn copy_to_host_async(
        &self,
        byte_offset: usize,
        dst: &mut [u8],
        stream: &CudaStream,
    ) -> Result<(), String> {
        debug_assert!(byte_offset + dst.len() <= self.bytes);
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyDtoHAsync)(
                    dst.as_mut_ptr().cast(),
                    self.ptr + byte_offset as u64,
                    dst.len(),
                    stream.raw,
                ),
                "cuMemcpyDtoHAsync",
            )
        }
    }

    #[cfg(test)]
    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<(), String> {
        debug_assert!(dst.len() <= self.bytes);
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuMemcpyDtoHAsync)(
                    dst.as_mut_ptr().cast(),
                    self.ptr,
                    dst.len(),
                    ptr::null_mut(),
                ),
                "cuMemcpyDtoHAsync",
            )?;
            self.ctx.api.check(
                (self.ctx.api.cuStreamSynchronize)(ptr::null_mut()),
                "cuStreamSynchronize",
            )
        }
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr != 0 {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.api.cuMemFree)(self.ptr);
            }
        }
    }
}

/// Page-locked (pinned) host memory for fast asynchronous H2D / D2H transfers.
pub(crate) struct PinnedBuffer<T: Copy> {
    ctx: Arc<CudaContext>,
    ptr: *mut T,
    len: usize,
}

unsafe impl<T: Copy + Send> Send for PinnedBuffer<T> {}
unsafe impl<T: Copy + Sync> Sync for PinnedBuffer<T> {}

impl<T: Copy> PinnedBuffer<T> {
    pub fn alloc(ctx: &Arc<CudaContext>, len: usize) -> Result<Self, String> {
        let bytes = (len * std::mem::size_of::<T>()).max(16);
        let mut raw: *mut c_void = ptr::null_mut();
        unsafe {
            ctx.api.check((ctx.api.cuMemAllocHost)(&mut raw, bytes), "cuMemAllocHost")?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            ptr: raw.cast::<T>(),
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_bytes(&self, count: usize) -> &[u8] {
        self.byte_slice(0..count)
    }

    #[inline]
    pub fn byte_slice(&self, range: Range<usize>) -> &[u8] {
        assert!(range.start <= range.end && range.end <= self.len);
        as_bytes(&self.as_slice()[range])
    }

    #[inline]
    pub fn as_bytes_mut(&mut self, count: usize) -> &mut [u8] {
        assert!(count <= self.len);
        unsafe {
            std::slice::from_raw_parts_mut(
                self.ptr.cast::<u8>(),
                count * std::mem::size_of::<T>(),
            )
        }
    }
}

impl<T: Copy> Drop for PinnedBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = self.ctx.make_current();
            unsafe {
                let _ = (self.ctx.api.cuMemFreeHost)(self.ptr.cast());
            }
        }
    }
}

pub(crate) struct CudaStream {
    ctx: Arc<CudaContext>,
    pub(crate) raw: CUstream,
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

impl CudaStream {
    pub fn new(ctx: &Arc<CudaContext>) -> Result<Self, String> {
        let mut raw: CUstream = ptr::null_mut();
        unsafe {
            ctx.api.check(
                (ctx.api.cuStreamCreate)(&mut raw, CU_STREAM_NON_BLOCKING),
                "cuStreamCreate",
            )?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            raw,
        })
    }

    #[inline]
    pub fn synchronize(&self) -> Result<(), String> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuStreamSynchronize)(self.raw), "cuStreamSynchronize")
        }
    }

    #[inline]
    pub fn wait_event(&self, event: &CudaEvent) -> Result<(), String> {
        unsafe {
            self.ctx.api.check(
                (self.ctx.api.cuStreamWaitEvent)(self.raw, event.raw, 0),
                "cuStreamWaitEvent",
            )
        }
    }

    #[inline]
    pub unsafe fn launch(
        &self,
        func: CudaFunction,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared_mem: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        self.ctx.api.check(
            (self.ctx.api.cuLaunchKernel)(
                func.0,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared_mem,
                self.raw,
                params.as_mut_ptr(),
                ptr::null_mut(),
            ),
            "cuLaunchKernel",
        )
    }

    pub fn capture_graph(
        &self,
        body: impl FnOnce(&CudaStream) -> Result<(), String>,
    ) -> Result<Option<CudaGraphExec>, String> {
        let api = self.ctx.api;
        if !api.supports_graphs() {
            return Ok(None);
        }
        let begin = api.cuStreamBeginCapture.unwrap();
        let end = api.cuStreamEndCapture.unwrap();
        let destroy_graph = api.cuGraphDestroy.unwrap();
        unsafe {
            api.check(begin(self.raw, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "cuStreamBeginCapture")?;
        }
        let body_res = body(self);
        let mut graph: CUgraph = ptr::null_mut();
        let end_res = unsafe { end(self.raw, &mut graph) };
        if let Err(e) = body_res {
            if !graph.is_null() {
                unsafe {
                    let _ = destroy_graph(graph);
                }
            }
            return Err(e);
        }
        api.check(end_res, "cuStreamEndCapture")?;

        let mut exec: CUgraphExec = ptr::null_mut();
        let inst_res = unsafe {
            if let Some(f) = api.cuGraphInstantiateWithFlags {
                f(&mut exec, graph, 0)
            } else {
                let f = api.cuGraphInstantiateV2.unwrap();
                f(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0)
            }
        };
        unsafe {
            let _ = destroy_graph(graph);
        }
        api.check(inst_res, "cuGraphInstantiate")?;
        Ok(Some(CudaGraphExec {
            ctx: Arc::clone(&self.ctx),
            raw: exec,
        }))
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        unsafe {
            let _ = (self.ctx.api.cuStreamDestroy)(self.raw);
        }
    }
}

pub(crate) struct CudaEvent {
    ctx: Arc<CudaContext>,
    pub(crate) raw: CUevent,
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

impl CudaEvent {
    pub fn new(ctx: &Arc<CudaContext>, timed: bool) -> Result<Self, String> {
        let mut raw: CUevent = ptr::null_mut();
        let flags = if timed { CU_EVENT_DEFAULT } else { CU_EVENT_DISABLE_TIMING };
        unsafe {
            ctx.api.check((ctx.api.cuEventCreate)(&mut raw, flags), "cuEventCreate")?;
        }
        Ok(Self {
            ctx: Arc::clone(ctx),
            raw,
        })
    }

    #[inline]
    pub fn record(&self, stream: &CudaStream) -> Result<(), String> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuEventRecord)(self.raw, stream.raw), "cuEventRecord")
        }
    }

    #[inline]
    pub fn synchronize(&self) -> Result<(), String> {
        unsafe {
            self.ctx
                .api
                .check((self.ctx.api.cuEventSynchronize)(self.raw), "cuEventSynchronize")
        }
    }

    #[inline]
    pub fn elapsed_ms(start: &CudaEvent, end: &CudaEvent) -> Result<f64, String> {
        let mut ms: f32 = 0.0;
        unsafe {
            start.ctx.api.check(
                (start.ctx.api.cuEventElapsedTime)(&mut ms, start.raw, end.raw),
                "cuEventElapsedTime",
            )?;
        }
        Ok(ms as f64)
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        let _ = self.ctx.make_current();
        unsafe {
            let _ = (self.ctx.api.cuEventDestroy)(self.raw);
        }
    }
}

pub(crate) struct CudaGraphExec {
    ctx: Arc<CudaContext>,
    raw: CUgraphExec,
}

unsafe impl Send for CudaGraphExec {}
unsafe impl Sync for CudaGraphExec {}

impl CudaGraphExec {
    #[inline]
    pub fn launch(&self, stream: &CudaStream) -> Result<(), String> {
        let f = self.ctx.api.cuGraphLaunch.unwrap();
        unsafe { self.ctx.api.check(f(self.raw, stream.raw), "cuGraphLaunch") }
    }
}

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            let _ = self.ctx.make_current();
            if let Some(f) = self.ctx.api.cuGraphExecDestroy {
                unsafe {
                    let _ = f(self.raw);
                }
            }
        }
    }
}
