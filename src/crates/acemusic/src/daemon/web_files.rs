//! The web page's files, compiled into the program, and a version that changes when any of them does.

/// Every file `static_file` serves.
const STATIC_PATHS: [&str; 21] = [
    "/",
    "/app.js",
    "/stage-timeline.js",
    "/profile.js",
    "/i18n.js",
    "/locale.js",
    "/translations.js",
    "/score.js",
    "/score-worker.js",
    "/player.js",
    "/worklet.js",
    "/style.css",
    "/examples.json",
    "/prompts.js",
    "/abcjs.js",
    "/logo.jpg",
    "/manifest.webmanifest",
    "/sw.js",
    "/icon-192.png",
    "/icon-512.png",
    "/apple-touch-icon.png",
];

/// A name for the page files this program serves, sent with every reply. A page that was
/// loaded from another build sees it change and asks to be reloaded; a restart or a
/// rebuild with the same page files keeps it.
pub(super) fn page_version() -> &'static str {
    use sha2::{Digest, Sha256};
    static VERSION: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    VERSION.get_or_init(|| {
        let mut hasher = Sha256::new();
        for path in STATIC_PATHS {
            let (_, bytes) = static_file(path).expect("every listed path is served");
            hasher.update(path.as_bytes());
            hasher.update((bytes.len() as u64).to_le_bytes());
            hasher.update(bytes);
        }
        hasher.finalize()[..8]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    })
}

pub(super) fn static_file(path: &str) -> Option<(&'static str, &'static [u8])> {
    Some(match path {
        "/" => (
            "text/html; charset=utf-8",
            include_bytes!("../../../../web/index.html"),
        ),
        "/app.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/app.js"),
        ),
        "/stage-timeline.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/stage-timeline.js"),
        ),
        "/profile.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/profile.js"),
        ),
        "/locale.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../desktop/launcher/locale.js"),
        ),
        "/translations.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/translations.js"),
        ),
        "/i18n.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/i18n.js"),
        ),
        "/score.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/score.js"),
        ),
        "/score-worker.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/score-worker.js"),
        ),
        "/player.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/player.js"),
        ),
        "/worklet.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/worklet.js"),
        ),
        "/style.css" => (
            "text/css; charset=utf-8",
            include_bytes!("../../../../web/style.css"),
        ),
        "/examples.json" => (
            "application/json; charset=utf-8",
            include_bytes!("../../../../../acemusic/data/examples.json"),
        ),
        "/prompts.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/prompts.js"),
        ),
        "/abcjs.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/vendor/abcjs-basic-min.js"),
        ),
        "/logo.jpg" => ("image/jpeg", include_bytes!("../../../../web/logo.jpg")),
        "/manifest.webmanifest" => (
            "application/manifest+json; charset=utf-8",
            include_bytes!("../../../../web/manifest.webmanifest"),
        ),
        "/sw.js" => (
            "text/javascript; charset=utf-8",
            include_bytes!("../../../../web/sw.js"),
        ),
        "/icon-192.png" => ("image/png", include_bytes!("../../../../web/icon-192.png")),
        "/icon-512.png" => ("image/png", include_bytes!("../../../../web/icon-512.png")),
        "/apple-touch-icon.png" => (
            "image/png",
            include_bytes!("../../../../web/apple-touch-icon.png"),
        ),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_page_version_names_every_served_file() {
        assert!(STATIC_PATHS.iter().all(|path| static_file(path).is_some()));
        assert_eq!(page_version().len(), 16);
        assert_eq!(page_version(), page_version());
    }
}
