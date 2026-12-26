//! Small, stable API for embedding RapidRAW's RAW developer in other applications.
//!
//! The returned pixels are scene-linear RGB in RapidRAW's Rec.2020 working space.
//! They are deliberately kept as 32-bit floats; callers own display transforms.

use image::{DynamicImage, Rgb32FImage};
use serde_json::Value;
use std::hash::{Hash, Hasher};

pub use crate::decode::as_shot::AsShot;

/// Controls for a full-quality, non-destructive RAW develop pass.
#[derive(Clone, Copy, Debug)]
pub struct RawDevelopOptions {
    /// Use the faster binned demosaic path intended for interactive previews.
    pub fast_demosaic: bool,
    /// Chroma-noise reduction amount in the range 0.0..=1.0.
    pub denoise: f32,
    /// Repair isolated hot pixels before demosaicing.
    pub remove_hot_pixels: bool,
    /// Match the developed scene to the embedded camera preview when possible.
    pub match_camera: bool,
}

impl Default for RawDevelopOptions {
    fn default() -> Self {
        Self {
            fast_demosaic: false,
            denoise: 0.0,
            remove_hot_pixels: true,
            match_camera: false,
        }
    }
}

/// Develop a camera RAW file into scene-linear Rec.2020 RGB32F.
///
/// This calls RapidRAW's own sensor-domain pipeline: DNG opcodes, linearization,
/// camera white balance, CFA demosaicing, camera-to-working-space conversion,
/// highlight reconstruction and the selected CPU/GPU fallback path.
pub fn develop_raw_to_linear_rgb32f(
    file_bytes: &[u8],
    options: RawDevelopOptions,
) -> Result<Rgb32FImage, String> {
    if file_bytes.is_empty() {
        return Err("RAW source is empty".to_string());
    }
    if !options.denoise.is_finite() || !(0.0..=1.0).contains(&options.denoise) {
        return Err("RAW denoise amount must be finite and between 0 and 1".to_string());
    }

    let developed = crate::decode::raw_processing::develop_raw_image(
        file_bytes,
        options.fast_demosaic,
        2.5,
        options.denoise,
        options.remove_hot_pixels,
        options.match_camera,
        None,
    )
    .map_err(|error| format!("RapidRAW RAW development failed: {error:#}"))?;

    let image = developed.image.to_rgb32f();
    if image.width() == 0 || image.height() == 0 {
        return Err("RapidRAW returned an empty developed image".to_string());
    }
    if image.as_raw().iter().any(|channel| !channel.is_finite()) {
        return Err("RapidRAW returned non-finite RGB values".to_string());
    }
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::{RawDevelopOptions, develop_raw_to_linear_rgb32f};

    #[test]
    fn rejects_empty_raw_source() {
        assert!(develop_raw_to_linear_rgb32f(&[], RawDevelopOptions::default()).is_err());
    }

    #[test]
    fn rejects_invalid_denoise_amount() {
        let options = RawDevelopOptions { denoise: f32::NAN, ..Default::default() };
        assert!(develop_raw_to_linear_rgb32f(b"not a RAW file", options).is_err());
        let options = RawDevelopOptions { denoise: 1.01, ..Default::default() };
        assert!(develop_raw_to_linear_rgb32f(b"not a RAW file", options).is_err());
    }
}
/// Attach RapidRAW's reusable editor state to a host Tauri application.
///
/// Call this from the host builder's `setup` callback before registering commands
/// that use the embedded render pipeline. The host must provide a webview window
/// named `main` when GPU surface presentation is enabled.
#[cfg(feature = "motionpro-engine")]
pub fn setup_embedded(app: &mut tauri::App) -> Result<(), String> {
    use tauri::Manager;

    let app_handle = app.handle().clone();
    if !app.manage(crate::app::state::AppState::new()) {
        return Err("RapidRAW embedded state was already registered".to_string());
    }
    crate::render::gpu::context::register_app_handle(&app_handle);
    Ok(())
}

/// Initialize RapidRAW's own WGPU context for an embedded host application.
#[cfg(feature = "motionpro-engine")]
pub fn initialize_gpu(app_handle: &tauri::AppHandle) -> Result<(), String> {
    use tauri::Manager;

    let state = app_handle.state::<crate::app::state::AppState>();
    crate::render::gpu::context::get_or_init_gpu_context(&state, app_handle).map(|_| ())
}
/// Read the camera's as-shot white balance and exposure metadata using RapidRAW's decoder.
pub fn raw_as_shot(path: &str, file_bytes: &[u8]) -> AsShot {
    crate::decode::as_shot::as_shot_from_bytes(path, file_bytes)
}

/// Render a decoded image with RapidRAW's GPU adjustment pipeline.
///
/// The result is a display-ready image. The GPU processor, shader suite, adjustment
/// mapping, and readback path are all RapidRAW's existing implementation.
pub fn render_preview_with_gpu(
    app_handle: &tauri::AppHandle,
    source_image: &DynamicImage,
    path: &str,
    adjustments: &Value,
    is_raw: bool,
    as_shot: AsShot,
) -> Result<DynamicImage, String> {
    use tauri::Manager;

    let state = app_handle.state::<crate::app::state::AppState>();
    let context = crate::render::gpu::context::get_or_init_gpu_context(&state, app_handle)?;
    let render_options =
        crate::render::options::resolve_render_options_from_handle(app_handle, is_raw);
    let all_adjustments = crate::render::uniforms::get_all_adjustments_from_json(
        adjustments,
        is_raw,
        as_shot,
        render_options,
    );

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source_image.as_bytes().hash(&mut hasher);
    path.hash(&mut hasher);
    let source = crate::render::source::RenderSource::new(
        source_image,
        hasher.finish(),
        adjustments,
        crate::render::source::SourceTransform::from_adjustments(path, adjustments),
    );
    let request = crate::render::gpu::processor::RenderRequest {
        adjustments: all_adjustments,
        mask_bitmaps: &[],
        mask_cache_key: None,
        lut: None,
        roi: None,
        hsl_probe: false,
        motion_blur: crate::effects::motion_blur::MotionBlurs {
            blurs: Vec::new(),
            depth: None,
        },
    };

    crate::render::gpu::output::process_and_get_dynamic_image_with_precision(
        &context,
        &state,
        &source,
        request,
        "motionpro-embedded-preview",
        crate::render::gpu::processor::RenderOutputPrecision::EightBit,
    )
}

/// Render directly into RapidRAW's native WGPU display surface.
///
/// Unlike the CPU-readback preview API, this requests a display output from
/// RapidRAW's renderer. The renderer keeps the result on the GPU and skips
/// CPU readback. The host must provide a visible Tauri window named main.
#[cfg(feature = "motionpro-engine")]
pub fn render_preview_to_display(
    app_handle: &tauri::AppHandle,
    source_image: &DynamicImage,
    path: &str,
    adjustments: &Value,
    is_raw: bool,
    as_shot: AsShot,
) -> Result<(), String> {
    use tauri::Manager;

    let state = app_handle.state::<crate::app::state::AppState>();
    let context = crate::render::gpu::context::get_or_init_gpu_context(&state, app_handle)?;
    if context.display.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
        return Err("RapidRAW native WGPU display surface is unavailable".to_string());
    }

    let render_options =
        crate::render::options::resolve_render_options_from_handle(app_handle, is_raw);
    let all_adjustments = crate::render::uniforms::get_all_adjustments_from_json(
        adjustments,
        is_raw,
        as_shot,
        render_options,
    );

    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    source_image.as_bytes().hash(&mut hasher);
    path.hash(&mut hasher);
    let source = crate::render::source::RenderSource::new(
        source_image,
        hasher.finish(),
        adjustments,
        crate::render::source::SourceTransform::from_adjustments(path, adjustments),
    );
    let request = crate::render::gpu::processor::RenderRequest {
        adjustments: all_adjustments,
        mask_bitmaps: &[],
        mask_cache_key: None,
        lut: None,
        roi: None,
        hsl_probe: false,
        motion_blur: crate::effects::motion_blur::MotionBlurs {
            blurs: Vec::new(),
            depth: None,
        },
    };
    let display_output = crate::render::gpu::display::DisplayOutput {
        target: crate::app::state::PreviewTarget::Editor,
        layer: crate::render::gpu::display::DisplayLayer::Edited,
        to_viewer: false,
        content: crate::render::gpu::display::display_content_key(path),
        precision: crate::render::gpu::processor::RenderOutputPrecision::EightBit,
        cutout: None,
    };

    crate::render::gpu::output::process_and_get_dynamic_image_with_analytics(
        &context,
        &state,
        &source,
        request,
        "motionpro-native-display",
        Some(display_output),
        None,
    )
    .map(|_| ())
}

/// Geometry for positioning RapidRAW's native display over the editor canvas.
#[cfg(feature = "motionpro-engine")]
#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EmbeddedDisplayTransform {
    pub path: String,
    pub window_width: f32,
    pub window_height: f32,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub clip_x: f32,
    pub clip_y: f32,
    pub clip_width: f32,
    pub clip_height: f32,
    pub bg_primary: [f32; 4],
    pub bg_secondary: [f32; 4],
}

/// Synchronize the native WGPU surface with the host's editor canvas.
#[cfg(feature = "motionpro-engine")]
#[tauri::command]
pub fn update_embedded_display_transform(
    app_handle: tauri::AppHandle,
    payload: EmbeddedDisplayTransform,
) -> Result<bool, String> {
    use tauri::Manager;

    let state = app_handle.state::<crate::app::state::AppState>();
    let Some(context) = crate::render::gpu::context::current_gpu_context(&state) else {
        return Ok(false);
    };
    let mut display_lock = context.display.lock().unwrap_or_else(|e| e.into_inner());
    let Some(display) = display_lock.as_mut() else {
        return Ok(false);
    };

    let content = crate::render::gpu::display::display_content_key(&payload.path);
    let rect_applied = display.place_editor_rect(
        &context.device,
        Some(content),
        [payload.x, payload.y, payload.width, payload.height],
    );
    display.latest_transform.clip = [
        payload.clip_x,
        payload.clip_y,
        payload.clip_width,
        payload.clip_height,
    ];
    display.latest_transform.window = [payload.window_width, payload.window_height];
    display.set_backgrounds(payload.bg_primary, payload.bg_secondary);
    let presented = display.flush(&context.device, &context.queue);
    Ok(rect_applied && presented)
}
