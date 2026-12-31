//! EasyScanner native core and its JNI bridge to
//! `com.rawmechatronics.easyscanner.NativeLib`.
//!
//! The app owns one engine handle and calls every function on the same
//! processing thread. Camera planes arrive as direct `ByteBuffer`s and are
//! read in place; the result is written into a caller-owned `float[]`.

mod board;
mod calib;
mod engine;
mod frame_out;

#[cfg(test)]
mod e2e_tests;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;

use jni::JNIEnv;
use jni::objects::{ JByteBuffer, JClass, JFloatArray, JString, JDoubleArray };
use jni::sys::{jboolean, jdouble, jint, jlong, jstring};
use scan_algo::laser::YuvFrame;

use engine::Engine;

// Re-export cached Wide YUV staging symbols so `libsupervins_jni.so` (`GpuLaserRidge` /
// high-res zero-copy ridge) can read straight from `GpuLaserPass1`'s `HOST_CACHED` Vulkan 1.3
// buffer via `dlopen("libeasyscanner_core.so", RTLD_NOLOAD | RTLD_LAZY)` + `dlsym` instead
// of performing a second uncached Camera2 gralloc read every laser frame.
pub use scan_algo::gpu_laser::easyscan_borrow_cached_wide_yuv;
pub use scan_algo::gpu_laser::easyscan_copy_cached_wide_yuv;
pub use scan_algo::gpu_laser::easyscan_gpu_classify_ridge_hi;

/// Run `f`, turning an `Err` or a panic into a Java `RuntimeException`.
fn guard<'l, R>(env: &mut JNIEnv<'l>, fallback: R, f: impl FnOnce(&mut JNIEnv<'l>) -> Result<R, String>) -> R {
    let msg = match catch_unwind(AssertUnwindSafe(|| f(&mut *env))) {
        Ok(Ok(v)) => return v,
        Ok(Err(m)) => m,
        Err(p) => p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "native panic".into()),
    };
    log::error!("{msg}");
    let _ = env.throw_new("java/lang/RuntimeException", msg);
    fallback
}

/// # Safety
/// `handle` must come from `nativeCreate` and not yet be destroyed.
unsafe fn engine<'a>(handle: jlong) -> Result<&'a mut Engine, String> {
    unsafe { (handle as *mut Engine).as_mut() }.ok_or_else(|| "engine handle is null".to_string())
}

fn string_arg(env: &mut JNIEnv, s: &JString) -> Result<String, String> {
    if s.is_null() {
        return Ok(String::new());
    }
    env.get_string(s).map(Into::into).map_err(|e| e.to_string())
}

fn new_string(env: &mut JNIEnv, s: &str) -> Result<jstring, String> {
    env.new_string(s).map(|j| j.into_raw()).map_err(|e| e.to_string())
}

fn buffer<'b>(env: &mut JNIEnv, buf: &JByteBuffer) -> Result<&'b [u8], String> {
    let ptr = env.get_direct_buffer_address(buf).map_err(|e| e.to_string())?;
    let len = env.get_direct_buffer_capacity(buf).map_err(|e| e.to_string())?;
    // SAFETY: a direct buffer's memory stays valid while the Java caller holds
    // the Image it belongs to, i.e. for the duration of this call.
    Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeCreate<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    files_dir: JString<'l>,
) -> jlong {
    #[cfg(target_os = "android")]
    android_logger::init_once(android_logger::Config::default().with_max_level(log::LevelFilter::Info).with_tag("EasyScanner"));
    guard(&mut env, 0, |env| {
        let dir = PathBuf::from(string_arg(env, &files_dir)?);
        let e = Engine::new(dir).map_err(|e| e.to_string())?;
        Ok(Box::into_raw(Box::new(e)) as jlong)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeDestroy<'l>(
    _env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
) {
    if handle != 0 {
        // SAFETY: the handle came from Box::into_raw in nativeCreate.
        drop(unsafe { Box::from_raw(handle as *mut Engine) });
    }
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeConfigure<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    json: JString<'l>,
) {
    guard(&mut env, (), |env| {
        let json = string_arg(env, &json)?;
        unsafe { engine(handle) }?.configure(&json)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeCommand<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    code: jint,
    arg: JString<'l>,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let arg = string_arg(env, &arg)?;
        let msg = unsafe { engine(handle) }?.command(code, &arg);
        new_string(env, &msg)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeMessages<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
) -> jstring {
    guard(&mut env, std::ptr::null_mut(), |env| {
        let msg = unsafe { engine(handle) }?.messages();
        new_string(env, &msg)
    })
}

fn validate_frame_geometry(
    width: jint,
    height: jint,
    y_stride: jint,
    uv_stride: jint,
    uv_pixel_stride: jint,
    yb_len: usize,
    ub_len: usize,
    vb_len: usize,
) -> Result<(usize, usize, usize, usize, usize), String> {
    if width < 16 || height < 16 || y_stride < width || uv_stride <= 0 || uv_pixel_stride <= 0 {
        return Err(format!(
            "bad frame geometry {width}x{height} y_stride {y_stride} uv_stride {uv_stride} ps {uv_pixel_stride}"
        ));
    }
    let (w, h) = (width as usize, height as usize);
    let (ys, uvs, ps) = (y_stride as usize, uv_stride as usize, uv_pixel_stride as usize);
    let y_need = (h - 1)
        .checked_mul(ys)
        .and_then(|v| v.checked_add(w))
        .ok_or_else(|| "y plane size overflow".to_string())?;
    let uv_need = (h / 2 - 1)
        .checked_mul(uvs)
        .and_then(|v| (w / 2 - 1).checked_mul(ps).and_then(|u| v.checked_add(u)))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| "uv plane size overflow".to_string())?;
    if yb_len < y_need || ub_len < uv_need || vb_len < uv_need {
        return Err("image planes smaller than their geometry".into());
    }
    Ok((w, h, ys, uvs, ps))
}

/// Process one YUV_420_888 frame with a camera pose and intrinsics supplied by an
/// external tracker (ARCore). `pose` is 16 row-major doubles, scan-frame -> camera
/// (R | t); `intrinsics` is [fx, fy, cx, cy, width, height, k1, k2, p1, p2, k3].
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeProcessAr<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    y: JByteBuffer<'l>,
    y_stride: jint,
    u: JByteBuffer<'l>,
    v: JByteBuffer<'l>,
    uv_stride: jint,
    uv_pixel_stride: jint,
    width: jint,
    height: jint,
    timestamp_ns: jlong,
    pose: JDoubleArray<'l>,
    intrinsics: JDoubleArray<'l>,
    up_sign: jdouble,
    out: JFloatArray<'l>,
) -> jint {
    guard(&mut env, 0, |env| {
        if env.get_array_length(&pose).map_err(|e| e.to_string())? < 16 {
            return Err("pose needs 16 doubles".into());
        }
        if env.get_array_length(&intrinsics).map_err(|e| e.to_string())? < 11 {
            return Err("intrinsics needs 11 doubles".into());
        }
        let mut p = [0f64; 16];
        env.get_double_array_region(&pose, 0, &mut p).map_err(|e| e.to_string())?;
        let mut ik = [0f64; 11];
        env.get_double_array_region(&intrinsics, 0, &mut ik).map_err(|e| e.to_string())?;
        if !p.iter().all(|v| v.is_finite()) || !ik.iter().all(|v| v.is_finite()) || !up_sign.is_finite()
            || ik[0] <= 0.0 || ik[1] <= 0.0
        {
            return Err("non-finite or non-positive AR pose/intrinsics".into());
        }
        let (yb, ub, vb) = (buffer(env, &y)?, buffer(env, &u)?, buffer(env, &v)?);
        let (w, h, ys, uvs, ps) = validate_frame_geometry(
            width, height, y_stride, uv_stride, uv_pixel_stride, yb.len(), ub.len(), vb.len(),
        )?;
        let camera_pose = scan_algo::geom::Pose {
            r: [[p[0], p[1], p[2]], [p[4], p[5], p[6]], [p[8], p[9], p[10]]],
            t: [p[3], p[7], p[11]],
        };
        let k = scan_algo::geom::Intrinsics {
            fx: ik[0],
            fy: ik[1],
            cx: ik[2],
            cy: ik[3],
            width: ik[4],
            height: ik[5],
            dist: [ik[6], ik[7], ik[8], ik[9], ik[10]],
        };
        let frame = YuvFrame {
            width: w,
            height: h,
            y: yb,
            y_stride: ys,
            u: ub,
            v: vb,
            uv_stride: uvs,
            uv_pixel_stride: ps,
        };
        let data = unsafe { engine(handle) }?
            .process_ar(&frame, timestamp_ns, camera_pose, k, up_sign)
            .map_err(|e| e.to_string())?;
        let cap = env.get_array_length(&out).map_err(|e| e.to_string())? as usize;
        if data.len() > cap {
            return Ok(-(data.len() as jint));
        }
        let n = data.len() as jint;
        env.set_float_array_region(&out, 0, data).map_err(|e| e.to_string())?;
        unsafe { engine(handle) }?.clear_events();
        Ok(n)
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserRoi<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    x0: jint,
    y0: jint,
    x1: jint,
    y1: jint,
) {
    guard(&mut env, (), |_| {
        unsafe { engine(handle) }?.set_next_laser_roi(x0, y0, x1, y1);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserRoiDepthMm<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    z_min_mm: jdouble,
    z_max_mm: jdouble,
) {
    guard(&mut env, (), |_| {
        unsafe { engine(handle) }?.set_next_laser_roi_depth_mm(z_min_mm, z_max_mm);
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLiveIntrinsics<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    fx_scale: jdouble,
    fy_scale: jdouble,
    d_cx_px: jdouble,
    d_cy_px: jdouble,
    active: jboolean,
) {
    guard(&mut env, (), |_| {
        unsafe { engine(handle) }?.set_live_intrinsics(fx_scale, fy_scale, d_cx_px, d_cy_px, active != 0);
        Ok(())
    })
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserPlane<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    nx: jdouble,
    ny: jdouble,
    nz: jdouble,
    d_mm: jdouble,
    active: jboolean,
) {
    guard(&mut env, (), |_| {
        unsafe { engine(handle) }?.set_laser_plane(nx, ny, nz, d_mm, active != 0);
        Ok(())
    })
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetSuppressSavedLaserPlane<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    suppress: jboolean,
) {
    guard(&mut env, (), |_| {
        unsafe { engine(handle) }?.set_suppress_saved_laser_plane(suppress != 0);
        Ok(())
    })
}

/// Process one YUV_420_888 frame (`timestamp_ns`: its sensor timestamp).
/// Returns the number of floats written to `out`, or `-needed` when `out` is
/// too small (nothing written).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeProcess<'l>(
    mut env: JNIEnv<'l>,
    _cls: JClass<'l>,
    handle: jlong,
    y: JByteBuffer<'l>,
    y_stride: jint,
    u: JByteBuffer<'l>,
    v: JByteBuffer<'l>,
    uv_stride: jint,
    uv_pixel_stride: jint,
    width: jint,
    height: jint,
    timestamp_ns: jlong,
    out: JFloatArray<'l>,
) -> jint {
    guard(&mut env, 0, |env| {
        let (yb, ub, vb) = (buffer(env, &y)?, buffer(env, &u)?, buffer(env, &v)?);
        let (w, h, ys, uvs, ps) = validate_frame_geometry(
            width, height, y_stride, uv_stride, uv_pixel_stride, yb.len(), ub.len(), vb.len(),
        )?;
        let frame = YuvFrame { width: w, height: h, y: yb, y_stride: ys, u: ub, v: vb, uv_stride: uvs, uv_pixel_stride: ps };
        let data = unsafe { engine(handle) }?.process(&frame, timestamp_ns).map_err(|e| e.to_string())?;
        let cap = env.get_array_length(&out).map_err(|e| e.to_string())? as usize;
        if data.len() > cap {
            return Ok(-(data.len() as jint));
        }
        let n = data.len() as jint;
        env.set_float_array_region(&out, 0, data).map_err(|e| e.to_string())?;
        unsafe { engine(handle) }?.clear_events();
        Ok(n)
    })
}

// ---------------------------------------------------------------------------
// JNI aliases for the bundled EasyScan library, whose Java package is
// com.rawmechatronics.easyscanner. The same core is also used by the
// com.tomppi.enderslicer.easyscan copy; both Java classes load the library,
// so both symbol families must exist in the one .so.
// ---------------------------------------------------------------------------

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeCreate<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    files_dir: JString<'l>,
) -> jlong {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeCreate(env, cls, files_dir)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeDestroy<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeDestroy(env, cls, handle)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeConfigure<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    json: JString<'l>,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeConfigure(env, cls, handle, json)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeCommand<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    code: jint,
    arg: JString<'l>,
) -> jstring {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeCommand(env, cls, handle, code, arg)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeMessages<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
) -> jstring {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeMessages(env, cls, handle)
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeProcessAr<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    y: JByteBuffer<'l>,
    y_stride: jint,
    u: JByteBuffer<'l>,
    v: JByteBuffer<'l>,
    uv_stride: jint,
    uv_pixel_stride: jint,
    width: jint,
    height: jint,
    timestamp_ns: jlong,
    pose: JDoubleArray<'l>,
    intrinsics: JDoubleArray<'l>,
    up_sign: jdouble,
    out: JFloatArray<'l>,
) -> jint {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeProcessAr(
        env, cls, handle, y, y_stride, u, v, uv_stride, uv_pixel_stride, width, height,
        timestamp_ns, pose, intrinsics, up_sign, out,
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetLaserRoi<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    x0: jint,
    y0: jint,
    x1: jint,
    y1: jint,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserRoi(env, cls, handle, x0, y0, x1, y1)
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetLaserRoiDepthMm<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    z_min_mm: jdouble,
    z_max_mm: jdouble,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserRoiDepthMm(
        env, cls, handle, z_min_mm, z_max_mm,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetLiveIntrinsics<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    fx_scale: jdouble,
    fy_scale: jdouble,
    d_cx_px: jdouble,
    d_cy_px: jdouble,
    active: jboolean,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLiveIntrinsics(
        env, cls, handle, fx_scale, fy_scale, d_cx_px, d_cy_px, active,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetLaserPlane<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    nx: jdouble,
    ny: jdouble,
    nz: jdouble,
    d_mm: jdouble,
    active: jboolean,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetLaserPlane(
        env, cls, handle, nx, ny, nz, d_mm, active,
    )
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetSuppressSavedLaserPlane<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    suppress: jboolean,
) {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeSetSuppressSavedLaserPlane(
        env, cls, handle, suppress,
    )
}

#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_com_rawmechatronics_easyscanner_NativeLib_nativeProcess<'l>(
    env: JNIEnv<'l>,
    cls: JClass<'l>,
    handle: jlong,
    y: JByteBuffer<'l>,
    y_stride: jint,
    u: JByteBuffer<'l>,
    v: JByteBuffer<'l>,
    uv_stride: jint,
    uv_pixel_stride: jint,
    width: jint,
    height: jint,
    timestamp_ns: jlong,
    out: JFloatArray<'l>,
) -> jint {
    Java_com_tomppi_enderslicer_easyscan_NativeLib_nativeProcess(
        env, cls, handle, y, y_stride, u, v, uv_stride, uv_pixel_stride, width, height,
        timestamp_ns, out,
    )
}
