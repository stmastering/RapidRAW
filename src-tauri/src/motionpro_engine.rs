//! Small, stable API for embedding RapidRAW's RAW developer in other applications.
//!
//! The returned pixels are scene-linear RGB in RapidRAW's Rec.2020 working space.
//! They are deliberately kept as 32-bit floats; callers own display transforms.

use image::Rgb32FImage;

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
