//! The LoRA registry: packs of LoRAs published under one root URL (a Hugging Face bucket by default, see the catalog's
//! `lora_registry`), listed in `index.json`. The app reads the index to offer every LoRA with its author, license and
//! guide, and installs one as `<library>/registry/<author>/<pack>/<lora>.safetensors` plus a `.dotsmith.json` sidecar
//! that tells the catalog how to run it.
//!
//! The registry's source is one folder per pack, `packs/<author>/<pack>/pack.json`, next to the files it hosts.
//! `build` checks every pack and writes `index.json`: file paths relative to the root, with size and SHA-256.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

use crate::model::Family;

/// The index format this build reads and writes.
pub const SCHEMA: u32 = 1;

/// Statuses a LoRA can declare.
pub const STATUSES: [&str; 3] = ["stable", "experimental", "deprecated"];

/// What a LoRA can need beyond a text prompt, and whether this build of Dotsmith provides it.
pub const REQUIREMENTS: [(&str, bool); 1] = [("reference-image", false)];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Index {
    pub schema: u32,
    pub packs: Vec<Pack>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Pack {
    /// `<author>/<pack>`, the pack's folder under `packs/`.
    pub id: String,
    pub name: String,
    pub version: String,
    pub author: Author,
    pub summary: String,
    /// Family id of the base model the LoRAs patch (`krea2`, `qwen21`, ...).
    pub family: String,
    pub license: License,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub homepage: Option<String>,
    /// The usage guide (Markdown).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub guide: Option<FileRef>,
    /// Files installed with any LoRA of the pack: license text, notice.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileRef>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    /// Showcase images (PNG) for the pack's page.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub previews: Vec<FileRef>,
    pub loras: Vec<Lora>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Author {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    /// Hugging Face user or organization (its avatar is the pack's icon).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub huggingface: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct License {
    pub id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Lora {
    /// File stem once installed: `[a-z0-9-]`, unique in the pack.
    pub id: String,
    pub name: String,
    pub summary: String,
    /// One of `STATUSES`.
    pub status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger: Option<String>,
    pub file: FileRef,
    /// How Dotsmith runs it: the keys of a `.dotsmith.json` sidecar (`scale`, `background`, `template`, `walk`).
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub settings: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended: Option<Recommended>,
    /// Complete prompts that show the LoRA at its best.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub examples: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    /// Inputs it needs beyond a text prompt, from `REQUIREMENTS`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub requires: Vec<String>,
    /// Sprites it drew (PNG, at sprite size or a whole-number enlargement).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub previews: Vec<FileRef>,
}

impl Lora {
    /// The requirements this build of Dotsmith cannot meet (unknown ones included).
    pub fn unmet(&self) -> Vec<String> {
        self.requires.iter().filter(|r| !REQUIREMENTS.iter().any(|(k, ok)| k == r && *ok)).cloned().collect()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Recommended {
    /// `base` or `turbo`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
}

/// A file of the registry (`path`, relative to the root) or one hosted elsewhere (`url`). In a `pack.json`, `path` is
/// relative to the pack's folder and size and hash are filled by `build`; a `url` carries both.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FileRef {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(default)]
    pub size: u64,
    #[serde(default)]
    pub sha256: String,
}

impl FileRef {
    /// Where to download it, for a registry whose files are served under `root` (ends with `/`).
    pub fn url_in(&self, root: &str) -> Option<String> {
        self.url.clone().or_else(|| self.path.as_ref().map(|p| format!("{root}{}", p.split('/').map(encode).collect::<Vec<_>>().join("/"))))
    }

    /// The file name it is installed under.
    pub fn name(&self) -> String {
        let p = self.path.as_deref().or(self.url.as_deref()).unwrap_or("");
        p.rsplit('/').next().unwrap_or(p).split('?').next().unwrap_or("").to_string()
    }
}

/// Percent-encoding of one path segment.
fn encode(seg: &str) -> String {
    seg.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

impl Index {
    pub fn parse(text: &str) -> Result<Index> {
        let index: Index = serde_json::from_str(text).context("index.json")?;
        ensure!(index.schema <= SCHEMA, "the registry uses index schema {}; this Dotsmith reads up to {SCHEMA}: update Dotsmith", index.schema);
        Ok(index)
    }
}

impl Pack {
    pub fn family(&self) -> Option<Family> {
        Family::from_id(&self.family)
    }

    /// `<library>/registry/<author>/<pack>`.
    pub fn install_dir(&self, library: &Path) -> PathBuf {
        self.id.split('/').fold(library.join("registry"), |p, s| p.join(s))
    }

    pub fn lora_path(&self, library: &Path, lora: &Lora) -> PathBuf {
        self.install_dir(library).join(format!("{}.safetensors", lora.id))
    }

    /// Installed: the file is there with the published size.
    pub fn installed(&self, library: &Path, lora: &Lora) -> bool {
        self.lora_path(library, lora).metadata().is_ok_and(|m| lora.file.size == 0 || m.len() == lora.file.size)
    }

    /// What the catalog reads next to the installed file: the LoRA's settings plus its base, trigger and origin.
    pub fn sidecar(&self, lora: &Lora) -> Value {
        let mut v = lora.settings.clone();
        v.insert("base".into(), json!(self.family));
        if let Some(t) = &lora.trigger {
            v.entry("trigger").or_insert_with(|| json!(t));
        }
        v.insert("name".into(), json!(lora.name));
        v.insert("pack".into(), json!(self.id));
        v.insert("version".into(), json!(self.version));
        v.insert("license".into(), json!(self.license.name));
        Value::Object(v)
    }

    /// Writes the sidecar of `lora` into the pack's install folder.
    pub fn write_sidecar(&self, library: &Path, lora: &Lora) -> Result<()> {
        let dir = self.install_dir(library);
        std::fs::create_dir_all(&dir)?;
        let text = serde_json::to_string_pretty(&self.sidecar(lora))?;
        std::fs::write(dir.join(format!("{}.dotsmith.json", lora.id)), text + "\n")?;
        Ok(())
    }
}

fn valid_id(s: &str) -> bool {
    !s.is_empty() && !s.starts_with('-') && !s.ends_with('-') && s.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
}

fn sha256(path: &Path) -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path).with_context(|| path.display().to_string())?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

/// A pack file relative to the pack folder, made relative to the root with its size and hash; a URL is kept as given.
fn resolve(root: &Path, pack_dir: &Path, f: &FileRef, what: &str) -> Result<FileRef> {
    match (&f.path, &f.url) {
        (Some(_), Some(_)) => bail!("{what}: give either path or url"),
        (None, None) => bail!("{what}: no path or url"),
        (None, Some(url)) => {
            ensure!(url.starts_with("https://"), "{what}: {url} is not an https URL");
            ensure!(f.size > 0 && f.sha256.len() == 64, "{what}: a url needs its size and sha256");
            Ok(f.clone())
        }
        (Some(rel), None) => {
            ensure!(!rel.contains("..") && !rel.starts_with('/') && !rel.contains('\\'), "{what}: {rel} must stay inside the pack");
            let file = pack_dir.join(rel);
            let size = file.metadata().with_context(|| format!("{what}: {} is missing", file.display()))?.len();
            let path = file.strip_prefix(root)?.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect::<Vec<_>>().join("/");
            Ok(FileRef { path: Some(path), url: None, size, sha256: sha256(&file)? })
        }
    }
}

fn previews(root: &Path, pack_dir: &Path, files: &[FileRef], what: &str) -> Result<Vec<FileRef>> {
    files
        .iter()
        .map(|f| {
            let r = resolve(root, pack_dir, f, what)?;
            ensure!(r.name().to_ascii_lowercase().ends_with(".png"), "{what}: {} is not a PNG", r.name());
            Ok(r)
        })
        .collect()
}

/// Reads and checks `packs/<author>/<pack>/pack.json`.
pub fn read_pack(root: &Path, pack_dir: &Path) -> Result<Pack> {
    let file = pack_dir.join("pack.json");
    let text = std::fs::read_to_string(&file).with_context(|| file.display().to_string())?;
    let mut p: Pack = serde_json::from_str(&text).with_context(|| file.display().to_string())?;
    let rel = pack_dir.strip_prefix(root.join("packs")).context("packs live in packs/<author>/<pack>")?;
    let want = rel.components().map(|c| c.as_os_str().to_string_lossy().to_string()).collect::<Vec<_>>().join("/");
    ensure!(p.id == want, "{}: id {:?} must be its folder, {want:?}", file.display(), p.id);
    ensure!(p.id.split('/').count() == 2 && p.id.split('/').all(valid_id), "{}: id must be <author>/<pack> in [a-z0-9-]", p.id);
    ensure!(!p.name.trim().is_empty() && !p.summary.trim().is_empty() && !p.author.name.trim().is_empty(), "{}: name, summary and author are required", p.id);
    ensure!(!p.version.trim().is_empty(), "{}: version is required", p.id);
    ensure!(!p.license.id.is_empty() && !p.license.name.is_empty(), "{}: license id and name are required", p.id);
    ensure!(p.family().is_some(), "{}: unknown family {:?}", p.id, p.family);
    ensure!(!p.loras.is_empty(), "{}: no LoRAs", p.id);
    if p.guide.is_none() && pack_dir.join("README.md").is_file() {
        p.guide = Some(FileRef { path: Some("README.md".into()), ..Default::default() });
    }
    if let Some(g) = &p.guide {
        p.guide = Some(resolve(root, pack_dir, g, &format!("{} guide", p.id))?);
    }
    p.files = p.files.iter().map(|f| resolve(root, pack_dir, f, &format!("{} files", p.id))).collect::<Result<_>>()?;
    p.previews = previews(root, pack_dir, &p.previews, &format!("{} previews", p.id))?;
    let mut seen = std::collections::HashSet::new();
    for l in &mut p.loras {
        let what = format!("{}/{}", p.id, l.id);
        ensure!(valid_id(&l.id), "{what}: id must be [a-z0-9-]");
        ensure!(seen.insert(l.id.clone()), "{what}: id used twice");
        ensure!(!l.name.trim().is_empty() && !l.summary.trim().is_empty(), "{what}: name and summary are required");
        ensure!(STATUSES.contains(&l.status.as_str()), "{what}: status must be one of {STATUSES:?}");
        for r in &l.requires {
            ensure!(REQUIREMENTS.iter().any(|(k, _)| k == r), "{what}: unknown requirement {r:?}");
        }
        if let Some(bg) = l.settings.get("background").and_then(Value::as_str) {
            ensure!(crate::manifest::parse_hex(bg).is_some(), "{what}: background {bg:?} is not #RRGGBB");
        }
        if let Some(w) = l.settings.get("walk") {
            serde_json::from_value::<crate::catalog::WalkFormat>(w.clone()).with_context(|| format!("{what}: walk"))?;
        }
        l.file = resolve(root, pack_dir, &l.file, &what)?;
        l.previews = previews(root, pack_dir, &l.previews, &format!("{what} previews"))?;
        ensure!(l.file.name().ends_with(".safetensors"), "{what}: the file must be a .safetensors");
    }
    Ok(p)
}

/// Every pack under `<root>/packs`, checked, sorted by id.
pub fn build(root: &Path) -> Result<Index> {
    let mut packs = vec![];
    let dir = root.join("packs");
    for author in std::fs::read_dir(&dir).with_context(|| dir.display().to_string())?.flatten().filter(|e| e.path().is_dir()) {
        for pack in std::fs::read_dir(author.path())?.flatten().filter(|e| e.path().join("pack.json").is_file()) {
            packs.push(read_pack(root, &pack.path())?);
        }
    }
    packs.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(Index { schema: SCHEMA, packs })
}

/// `build` and write `<root>/index.json`.
pub fn write_index(root: &Path) -> Result<Index> {
    let index = build(root)?;
    std::fs::write(root.join("index.json"), serde_json::to_string_pretty(&index)? + "\n")?;
    Ok(index)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dotsmith-registry-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn pack_json(id: &str) -> Value {
        json!({
            "id": id, "name": "Pixel", "version": "1.0.0", "summary": "Pixel art.", "family": "krea2",
            "author": {"name": "Someone"}, "license": {"id": "mit", "name": "MIT"},
            "files": [{"path": "NOTICE"}],
            "loras": [{"id": "flora", "name": "Flora", "summary": "Plants.", "status": "stable", "trigger": "px_flora",
                       "file": {"path": "loras/flora.safetensors"},
                       "settings": {"scale": 16, "background": "#808080", "template": "px_flora, {prompt}"},
                       "previews": [{"path": "previews/flora.png"}]},
                      {"id": "remote", "name": "Remote", "summary": "Elsewhere.", "status": "experimental",
                       "file": {"url": "https://example.com/a b.safetensors", "size": 3, "sha256": "0".repeat(64)}}]
        })
    }

    fn write_pack(root: &Path, id: &str, pack: &Value) -> PathBuf {
        let dir = id.split('/').fold(root.join("packs"), |p, s| p.join(s));
        std::fs::create_dir_all(dir.join("loras")).unwrap();
        std::fs::write(dir.join("pack.json"), serde_json::to_string(pack).unwrap()).unwrap();
        std::fs::write(dir.join("loras/flora.safetensors"), b"abc").unwrap();
        std::fs::write(dir.join("NOTICE"), b"notice").unwrap();
        std::fs::write(dir.join("README.md"), b"# Guide").unwrap();
        std::fs::create_dir_all(dir.join("previews")).unwrap();
        std::fs::write(dir.join("previews/flora.png"), b"png").unwrap();
        dir
    }

    #[test]
    fn build_makes_paths_root_relative_and_hashes_files() {
        let root = tmp("build");
        write_pack(&root, "someone/pixel", &pack_json("someone/pixel"));
        let index = write_index(&root).unwrap();
        let p = &index.packs[0];
        let l = &p.loras[0];
        assert_eq!(l.file.path.as_deref(), Some("packs/someone/pixel/loras/flora.safetensors"));
        assert_eq!(l.file.size, 3);
        assert_eq!(l.file.sha256, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(p.guide.as_ref().and_then(|g| g.path.as_deref()), Some("packs/someone/pixel/README.md"));
        assert_eq!(p.files[0].path.as_deref(), Some("packs/someone/pixel/NOTICE"));
        assert_eq!(l.previews[0].path.as_deref(), Some("packs/someone/pixel/previews/flora.png"));
        let again = Index::parse(&std::fs::read_to_string(root.join("index.json")).unwrap()).unwrap();
        assert_eq!(again.packs[0].loras[1].file.url_in("https://h/x/"), Some("https://example.com/a b.safetensors".into()));
        assert_eq!(l.file.url_in("https://h/b/resolve/"), Some("https://h/b/resolve/packs/someone/pixel/loras/flora.safetensors".into()));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn build_rejects_bad_packs() {
        type Break = fn(&mut Value);
        let cases: [(&str, Break); 6] = [
            ("folder", |p| p["id"] = json!("someone/other")),
            ("status", |p| p["loras"][0]["status"] = json!("good")),
            ("family", |p| p["family"] = json!("sdxl")),
            ("escape", |p| p["loras"][0]["file"] = json!({"path": "../x.safetensors"})),
            ("hash", |p| p["loras"][1]["file"]["sha256"] = json!("")),
            ("twice", |p| p["loras"][1]["id"] = json!("flora")),
        ];
        for (name, break_it) in cases {
            let root = tmp(name);
            let mut p = pack_json("someone/pixel");
            break_it(&mut p);
            write_pack(&root, "someone/pixel", &p);
            assert!(build(&root).is_err(), "{name} should fail");
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[test]
    fn an_installed_lora_carries_a_sidecar_the_catalog_reads() {
        let root = tmp("install");
        let lib = root.join("library");
        write_pack(&root, "someone/pixel", &pack_json("someone/pixel"));
        let index = build(&root).unwrap();
        let (p, l) = (&index.packs[0], &index.packs[0].loras[0]);
        let dest = p.lora_path(&lib, l);
        assert_eq!(dest, lib.join("registry/someone/pixel/flora.safetensors"));
        assert!(!p.installed(&lib, l));
        p.write_sidecar(&lib, l).unwrap();
        std::fs::write(&dest, b"abc").unwrap();
        assert!(p.installed(&lib, l));
        let meta = crate::catalog::meta_of(&dest);
        assert_eq!((meta.family, meta.scale, meta.background), (Family::Krea2, 16, Some([128, 128, 128])));
        assert_eq!(meta.trigger.as_deref(), Some("px_flora"));
        assert_eq!(meta.template.as_deref(), Some("px_flora, {prompt}"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn a_newer_schema_asks_for_an_update() {
        assert!(Index::parse(r#"{"schema": 99, "packs": []}"#).is_err());
        assert!(Index::parse(r#"{"schema": 1, "packs": []}"#).is_ok());
    }
}
