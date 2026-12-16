//! The online LoRA registry (the catalog's `lora_registry`): its `index.json`, every pack's guide, preview images and
//! author avatar, fetched on a background thread. The index is read fresh every time and its last copy in
//! `%LOCALAPPDATA%\Dotsmith\cache\registry` is used offline; guides and previews are cached by their hash, so they are
//! read once.
use dotsmith_engine::registry::{FileRef, Index, Pack};
use gpui::RenderImage;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[derive(Clone, Default)]
pub enum State {
    #[default]
    Idle,
    Loading,
    Ready(Arc<Index>),
    Failed(String),
}

#[derive(Default)]
struct Shared {
    state: State,
    /// guide text by pack id
    guides: HashMap<String, String>,
    /// avatar by Hugging Face user
    avatars: HashMap<String, Arc<RenderImage>>,
    /// preview by its path in the registry: ready to draw, and its own pixels (the enlarged view renders those)
    previews: HashMap<String, (Arc<RenderImage>, Arc<image::RgbaImage>)>,
}

#[derive(Default)]
pub struct Registry {
    shared: Arc<Mutex<Shared>>,
    changed: Arc<AtomicBool>,
}

fn cache_dir() -> PathBuf {
    crate::settings::log_dir().parent().map(|p| p.join("cache").join("registry")).unwrap_or_else(|| std::env::temp_dir().join("dotsmith-registry"))
}

/// The URL the registry's files are served under (ends with `/`).
pub fn root() -> Option<String> {
    dotsmith_engine::manifest::lora_registry()
}

/// The registry's page for people: a bucket's or repo's page on huggingface.co.
pub fn web_url() -> Option<String> {
    root().map(|r| r.split("/resolve/").next().unwrap_or(&r).trim_end_matches('/').to_string())
}

fn agent() -> ureq::Agent {
    ureq::AgentBuilder::new().user_agent(concat!("Dotsmith/", env!("CARGO_PKG_VERSION"))).timeout(Duration::from_secs(20)).build()
}

fn get_text(agent: &ureq::Agent, url: &str) -> Result<String, String> {
    agent.get(url).call().map_err(|e| e.to_string())?.into_string().map_err(|e| e.to_string())
}

fn load_index(root: &str) -> Result<Index, String> {
    let cached = cache_dir().join("index.json");
    match get_text(&agent(), &format!("{root}index.json")).and_then(|t| Index::parse(&t).map(|i| (t, i)).map_err(|e| e.to_string())) {
        Ok((text, index)) => {
            let _ = std::fs::create_dir_all(cache_dir());
            let _ = std::fs::write(&cached, text);
            Ok(index)
        }
        Err(e) => std::fs::read_to_string(&cached).ok().and_then(|t| Index::parse(&t).ok()).ok_or(e),
    }
}

/// A registry file's bytes: from the cache when its hash is known, else downloaded and checked against the hash.
fn load_bytes(root: &str, f: &FileRef, ext: &str) -> Option<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let cached = (!f.sha256.is_empty()).then(|| cache_dir().join(format!("{}.{ext}", f.sha256)));
    if let Some(b) = cached.as_ref().and_then(|c| std::fs::read(c).ok()) {
        return Some(b);
    }
    let mut bytes = vec![];
    std::io::Read::read_to_end(&mut agent().get(&f.url_in(root)?).call().ok()?.into_reader(), &mut bytes).ok()?;
    if !f.sha256.is_empty() && format!("{:x}", Sha256::digest(&bytes)) != f.sha256 {
        return None;
    }
    if let Some(c) = cached {
        let _ = std::fs::create_dir_all(cache_dir());
        let _ = std::fs::write(c, &bytes);
    }
    Some(bytes)
}

fn load_guide(root: &str, pack: &Pack) -> Option<String> {
    String::from_utf8(load_bytes(root, pack.guide.as_ref()?, "md")?).ok()
}

/// A preview, enlarged with square pixels to at least 256 px so the UI can fit it into any frame and stay sharp.
fn load_preview(root: &str, f: &FileRef) -> Option<(Arc<RenderImage>, Arc<image::RgbaImage>)> {
    let im = image::load_from_memory(&load_bytes(root, f, "png")?).ok()?.to_rgba8();
    let (w, h) = im.dimensions();
    Some((crate::pixels::render(&im, crate::pixels::factor(w, h, 256)), Arc::new(im)))
}

/// Every preview a pack shows: its own, then each LoRA's.
pub fn previews_of(pack: &Pack) -> impl Iterator<Item = &FileRef> {
    pack.previews.iter().chain(pack.loras.iter().flat_map(|l| l.previews.iter()))
}

impl Registry {
    pub fn state(&self) -> State {
        self.shared.lock().unwrap().state.clone()
    }

    pub fn index(&self) -> Option<Arc<Index>> {
        match self.state() {
            State::Ready(i) => Some(i),
            _ => None,
        }
    }

    pub fn guide(&self, pack: &str) -> Option<String> {
        self.shared.lock().unwrap().guides.get(pack).cloned()
    }

    pub fn avatar(&self, user: &str) -> Option<Arc<RenderImage>> {
        self.shared.lock().unwrap().avatars.get(user).cloned()
    }

    pub fn preview(&self, f: &FileRef) -> Option<Arc<RenderImage>> {
        self.shared.lock().unwrap().previews.get(f.path.as_deref().or(f.url.as_deref())?).map(|p| p.0.clone())
    }

    /// A preview's own pixels, for the enlarged view.
    pub fn original(&self, f: &FileRef) -> Option<Arc<image::RgbaImage>> {
        self.shared.lock().unwrap().previews.get(f.path.as_deref().or(f.url.as_deref())?).map(|p| p.1.clone())
    }

    /// True once after anything finished loading (the UI repaints).
    pub fn take_changed(&self) -> bool {
        self.changed.swap(false, Ordering::SeqCst)
    }

    /// Load the index, the guides and the avatars once (`refresh` tries again).
    pub fn request(&self) {
        self.start(false);
    }

    /// Read everything from the registry again.
    pub fn refresh(&self) {
        self.start(true);
    }

    fn start(&self, force: bool) {
        let Some(root) = root() else { return };
        {
            let mut s = self.shared.lock().unwrap();
            if matches!(s.state, State::Loading) || (!force && !matches!(s.state, State::Idle)) {
                return;
            }
            s.state = State::Loading;
        }
        let (shared, changed) = (self.shared.clone(), self.changed.clone());
        std::thread::Builder::new()
            .name("registry".into())
            .spawn(move || {
                let index = load_index(&root).map(Arc::new);
                if let Err(e) = &index {
                    crate::log::error(&format!("registry: {e}"));
                }
                shared.lock().unwrap().state = match &index {
                    Ok(i) => State::Ready(i.clone()),
                    Err(e) => State::Failed(e.clone()),
                };
                changed.store(true, Ordering::SeqCst);
                let Ok(index) = index else { return };
                for p in &index.packs {
                    if let Some(g) = load_guide(&root, p) {
                        shared.lock().unwrap().guides.insert(p.id.clone(), g);
                        changed.store(true, Ordering::SeqCst);
                    }
                    if let Some(user) = p.author.huggingface.as_deref()
                        && !shared.lock().unwrap().avatars.contains_key(user)
                        && let Some(a) = crate::hf::avatar(user)
                    {
                        shared.lock().unwrap().avatars.insert(user.to_string(), a);
                        changed.store(true, Ordering::SeqCst);
                    }
                }
                for f in index.packs.iter().flat_map(previews_of) {
                    let Some(key) = f.path.clone().or_else(|| f.url.clone()) else { continue };
                    if !shared.lock().unwrap().previews.contains_key(&key)
                        && let Some(im) = load_preview(&root, f)
                    {
                        shared.lock().unwrap().previews.insert(key, im);
                        changed.store(true, Ordering::SeqCst);
                    }
                }
            })
            .ok();
    }
}

/// The Hugging Face repo a file URL belongs to, for access errors ("owner/name"), if it is one.
pub fn repo_of(url: &str) -> Option<String> {
    let rest = url.strip_prefix("https://huggingface.co/")?;
    let (repo, _) = rest.split_once("/resolve/")?;
    (repo.split('/').count() == 2).then(|| repo.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_urls_name_their_repo() {
        assert_eq!(repo_of("https://huggingface.co/dannywb/x-lora/resolve/abc/weights/a.safetensors").as_deref(), Some("dannywb/x-lora"));
        assert_eq!(repo_of("https://huggingface.co/buckets/a/b/resolve/packs/x.safetensors"), None);
        assert_eq!(repo_of("https://example.com/a/b/resolve/x"), None);
    }

    /// The live registry parses and every LoRA has a download URL: `cargo test -p dotsmith registry_is_live -- --ignored`.
    #[test]
    #[ignore]
    fn registry_is_live() {
        let root = root().expect("the catalog names a registry");
        let index = load_index(&root).unwrap();
        assert!(!index.packs.is_empty());
        for p in &index.packs {
            assert!(load_guide(&root, p).is_some(), "{} guide", p.id);
            for f in previews_of(p) {
                assert!(load_preview(&root, f).is_some(), "{} preview {:?}", p.id, f.path);
            }
            for l in &p.loras {
                let url = l.file.url_in(&root).unwrap();
                let r = agent().head(&url).call().unwrap_or_else(|e| panic!("{url}: {e}"));
                assert_eq!(r.header("Content-Length").and_then(|v| v.parse::<u64>().ok()), Some(l.file.size), "{url}");
            }
        }
    }
}
