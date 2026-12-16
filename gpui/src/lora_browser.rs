//! The LoRA browser: every pack of the online registry as a card (cover, author, base model, what is installed), with
//! search and filters, and each pack's page with its showcase, LoRAs, downloads and usage guide.
use dotsmith_engine::registry::{FileRef, Lora as RegistryLora, Pack};
use gpui::{AnyElement, ClipboardItem, Context, FontWeight, ObjectFit, RenderImage, SharedString, div, img, prelude::*, px, rgb};
use std::sync::Arc;

use super::model_hub::{avatar, badge, markdown, spec};
use super::{Keyboard, Level, Studio, button_i, icon_btn, tooltip};
use crate::download::{Item, gb};
use crate::hf::{self, Block};
use crate::icons::icon;
use crate::theme::*;
use crate::tr;

/// The download batch label of a registry pack (the progress bar shows under its card).
fn pack_label(pack: &Pack) -> String {
    format!("registry:{}", pack.id)
}

fn status_badge(status: &str) -> Option<gpui::Div> {
    match status {
        "experimental" => Some(badge("flask-conical", tr!("experimental", "experimental"), WARN())),
        "deprecated" => Some(badge("triangle-alert", tr!("obsoleto", "deprecated"), DANGER())),
        _ => None,
    }
}

/// A square frame holding a sprite (or a placeholder icon while it loads or when there is none).
fn sprite_tile(image: Option<Arc<RenderImage>>, size: f32) -> gpui::Div {
    let frame = div()
        .w(px(size))
        .h(px(size))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(px((size * 0.16).min(10.)))
        .bg(rgb(BG()))
        .border_1()
        .border_color(rgb(BORDER_SOFT()))
        .overflow_hidden();
    match image {
        Some(i) => frame.p(px((size * 0.08).max(3.))).child(img(i).size_full().object_fit(ObjectFit::Contain)),
        None => frame.child(icon("layers").size(px(size * 0.36)).text_color(rgb(MUTED_2()))),
    }
}

/// The largest whole-number enlargement of a `w` x `h` image that fits the enlarged view (1 when it is already bigger).
fn zoom_factor(w: u32, h: u32) -> u32 {
    (1040 / w.max(1)).min(680 / h.max(1)).max(1)
}

/// Width of `image` drawn `height` px tall.
fn width_at(image: &RenderImage, height: f32) -> f32 {
    let s = image.size(0);
    height * s.width.0 as f32 / (s.height.0 as f32).max(1.)
}

impl Studio {
    /// Shows a registry preview enlarged by the largest whole number that fits, so its pixels stay square.
    fn open_zoom(&mut self, f: &FileRef, cx: &mut Context<Self>) {
        let Some(im) = self.registry.original(f) else { return };
        let (w, h) = im.dimensions();
        let k = zoom_factor(w, h);
        let (sw, sh) = ((w * k) as f32, (h * k) as f32);
        // a big showcase is shrunk to the view; a sprite is enlarged k times
        let fit = (1040. / sw).min(680. / sh).min(1.);
        self.preview_zoom = Some((crate::pixels::render(&im, k), sw * fit, sh * fit));
        cx.notify();
    }

    /// Moves the showcase `step` images towards its end (negative: towards its start); `last` is the furthest start.
    fn step_showcase(&mut self, step: i32, last: usize, cx: &mut Context<Self>) {
        self.showcase_start = (self.showcase_start as i32 + step).clamp(0, last as i32) as usize;
        cx.notify();
    }

    /// A preview in a square frame that opens enlarged on click.
    fn preview_tile(&self, id: SharedString, f: &FileRef, size: f32, cx: &mut Context<Self>) -> AnyElement {
        let file = f.clone();
        div()
            .id(id)
            .flex_none()
            .rounded(px((size * 0.16).min(10.)))
            .cursor_pointer()
            .hover(|s| s.opacity(0.85))
            .child(sprite_tile(self.registry.preview(f), size))
            .on_click(cx.listener(move |this, _, _, cx| this.open_zoom(&file, cx)))
            .into_any_element()
    }

    pub(super) fn zoom_view(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let Some((im, w, h)) = self.preview_zoom.clone() else { return div().into_any_element() };
        let card = div()
            .id("zoom")
            .occlude()
            .p(px(14.))
            .rounded(px(14.))
            .bg(rgb(PANEL()))
            .border_1()
            .border_color(rgb(BORDER()))
            .shadow_lg()
            .flex()
            .flex_col()
            .items_end()
            .gap(px(8.))
            .child(icon_btn("zoom-close", "x").on_click(cx.listener(|this, _, _, cx| {
                this.preview_zoom = None;
                cx.notify();
            })))
            .child(div().w(px(w)).h(px(h)).rounded(px(8.)).bg(rgb(BG())).child(img(im).size_full().object_fit(ObjectFit::Contain)));
        self.modal_layer("zoom-veil", card, |s, _, _| s.preview_zoom = None, cx)
    }

    /// Downloads `loras` of `pack` into the LoRA library, with the pack's license files, after writing each LoRA's
    /// sidecar so the catalog runs it with its trigger, template, scale and background as soon as it lands.
    fn install_loras(&mut self, pack: &Pack, loras: Vec<RegistryLora>, cx: &mut Context<Self>) {
        let Some(library) = self.settings.lora_library() else {
            self.say(tr!("Elige una carpeta de LoRAs en Ajustes.", "Choose a LoRA folder in Settings."), Level::Error);
            cx.notify();
            return;
        };
        let Some(root) = crate::registry::root() else { return };
        let dir = pack.install_dir(&library);
        let item = |f: &dotsmith_engine::registry::FileRef, dest: std::path::PathBuf| -> Option<Item> {
            let url = f.url_in(&root)?;
            let repo = crate::registry::repo_of(&url).unwrap_or_else(|| pack.id.clone());
            let name = dest.file_name()?.to_string_lossy().to_string();
            Some(Item { name, url, dest, repo, sha256: (!f.sha256.is_empty()).then(|| f.sha256.clone()) })
        };
        let mut items = vec![];
        for l in &loras {
            if let Err(e) = pack.write_sidecar(&library, l) {
                self.say(e.to_string(), Level::Error);
                cx.notify();
                return;
            }
            if !pack.installed(&library, l) {
                items.extend(item(&l.file, pack.lora_path(&library, l)));
            }
        }
        for f in &pack.files {
            let dest = dir.join(f.name());
            if dest.metadata().map(|m| m.len()).ok() != Some(f.size) {
                items.extend(item(f, dest));
            }
        }
        self.start_download(&pack_label(pack), items, cx);
    }

    /// Loads an installed LoRA on the base variant its author recommends.
    fn use_lora(&mut self, pack: &Pack, lora: &RegistryLora, cx: &mut Context<Self>) {
        let Some(library) = self.settings.lora_library() else { return };
        let turbo = lora.recommended.as_ref().and_then(|r| r.variant.as_deref()).is_none_or(|v| v == "turbo");
        let Some(f) = self.model.families.iter().find(|f| f.id == pack.family) else { return };
        let Some(base) = f.variants.iter().find(|v| v.2 == turbo).or(f.variants.first()).map(|v| v.0.clone()) else { return };
        let path = pack.lora_path(&library, lora).to_string_lossy().to_string();
        self.switch_to(&base, &path);
        self.loras_open = false;
        cx.notify();
    }

    fn lora_row(&self, i: usize, pack: &Pack, lora: &RegistryLora, cx: &mut Context<Self>) -> AnyElement {
        let library = self.settings.lora_library();
        let installed = library.as_ref().is_some_and(|l| pack.installed(l, lora));
        let busy = self.downloads.progress().running;
        let unmet = lora.unmet();
        let size = (lora.file.size > 0).then(|| gb(lora.file.size));
        let chip = |t: String| div().font_family(MONO).text_size(px(11.)).text_color(rgb(MUTED_2())).child(t);
        let mut tags = div().flex().flex_wrap().items_center().gap_x(px(10.)).gap_y(px(4.));
        if let Some(t) = &lora.trigger {
            tags = tags.child(div().font_family(MONO).text_size(px(11.)).text_color(rgb(ACCENT())).child(t.clone()));
        }
        if let Some(s) = lora.settings.get("scale").and_then(|v| v.as_u64()) {
            tags = tags.child(chip(format!("x{s}")));
        }
        if let Some(r) = &lora.recommended
            && let (Some(w), Some(h)) = (r.width, r.height)
        {
            tags = tags.child(chip(format!("{w}×{h}")));
        }
        if lora.settings.contains_key("walk") {
            tags = tags.child(badge("footprints", tr!("hoja de caminar", "walk sheet"), GREEN()));
        }
        tags = tags.children(status_badge(&lora.status));
        let example = lora.examples.first().cloned();
        let action: AnyElement = if installed && unmet.is_empty() {
            let (p, l) = (pack.clone(), lora.clone());
            button_i(SharedString::from(format!("lora-use-{i}")), "play", tr!("Usar", "Use"))
                .on_click(cx.listener(move |this, _, _, cx| this.use_lora(&p, &l, cx)))
                .into_any_element()
        } else if installed {
            div()
                .flex()
                .items_center()
                .gap(px(6.))
                .child(icon("check").size(px(14.)).text_color(rgb(BLUE())))
                .child(div().text_size(px(11.5)).text_color(rgb(MUTED())).child(tr!("Instalado", "Installed")))
                .into_any_element()
        } else if busy {
            div().into_any_element()
        } else {
            let (p, l) = (pack.clone(), lora.clone());
            button_i(SharedString::from(format!("lora-dl-{i}")), "download", tr!("Descargar", "Download"))
                .on_click(cx.listener(move |this, _, _, cx| this.install_loras(&p, vec![l.clone()], cx)))
                .into_any_element()
        };
        let head = div()
            .flex()
            .items_start()
            .gap(px(10.))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(div().text_size(px(13.5)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(TEXT())).child(lora.name.clone()))
                    .child(div().font_family(MONO).text_size(px(10.5)).text_color(rgb(MUTED_2())).child(match &size {
                        Some(s) => format!("{} · {s}", lora.id),
                        None => lora.id.clone(),
                    })),
            )
            .child(div().flex_none().child(action));
        let body = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(7.))
            .child(head)
            .child(div().min_w_0().text_size(px(12.5)).line_height(px(19.)).text_color(rgb(MUTED())).child(lora.summary.clone()))
            .child(tags)
            .when_some(lora.notes.clone(), |d, n| d.child(div().min_w_0().text_size(px(11.5)).line_height(px(17.)).text_color(rgb(MUTED_2())).child(n)))
            .when_some(example, |d, ex| {
                d.child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(6.))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .p(px(8.))
                                .rounded(px(6.))
                                .bg(rgb(BG()))
                                .font_family(MONO)
                                .text_size(px(10.5))
                                .line_height(px(15.))
                                .text_color(rgb(MUTED()))
                                .line_clamp(3)
                                .child(ex.clone()),
                        )
                        .child(
                            icon_btn(SharedString::from(format!("lora-copy-{i}")), "copy")
                                .flex_none()
                                .w(px(24.))
                                .h(px(24.))
                                .tooltip(tooltip(tr!("Copiar el prompt de ejemplo", "Copy the example prompt")))
                                .on_click(cx.listener(move |_, _, _, cx| cx.write_to_clipboard(ClipboardItem::new_string(ex.clone())))),
                        ),
                )
            });
        let gallery = div().flex_none().flex().flex_col().gap(px(6.)).children(match lora.previews.is_empty() {
            true => vec![sprite_tile(None, 104.).into_any_element()],
            false => lora
                .previews
                .iter()
                .take(2)
                .enumerate()
                .map(|(j, f)| self.preview_tile(SharedString::from(format!("lora-prev-{i}-{j}")), f, 104., cx))
                .collect(),
        });
        div().p(px(14.)).flex().items_start().gap(px(14.)).border_t_1().border_color(rgb(BORDER_SOFT())).child(gallery).child(body).into_any_element()
    }

    fn pack_detail(&self, pack: &Pack, cx: &mut Context<Self>) -> AnyElement {
        let library = self.settings.lora_library();
        let missing: Vec<RegistryLora> = pack.loras.iter().filter(|l| !library.as_ref().is_some_and(|lib| pack.installed(lib, l))).cloned().collect();
        let missing_bytes: u64 = missing.iter().map(|l| l.file.size).sum();
        let busy = self.downloads.progress().running;
        let family = self.model.families.iter().find(|f| f.id == pack.family).map(|f| f.label.clone()).unwrap_or_else(|| pack.family.clone());
        let mut header = div()
            .flex()
            .items_center()
            .gap(px(12.))
            .child(avatar(pack.author.huggingface.as_deref().and_then(|u| self.registry.avatar(u)), &pack.author.name, 44.))
            .child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(2.))
                    .child(div().text_size(px(18.)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(TEXT())).child(pack.name.clone()))
                    .child(div().font_family(MONO).text_size(px(11.5)).text_color(rgb(MUTED())).child(format!("{} · v{}", pack.id, pack.version))),
            );
        if let Some(url) = pack.homepage.clone() {
            header = header.child(button_i("pack-home", "external-link", tr!("Fuente", "Source")).on_click(cx.listener(move |_, _, _, cx| cx.open_url(&url))));
        }

        let link = |id: &'static str, text: String, url: Option<String>| -> AnyElement {
            match url {
                Some(url) => div()
                    .id(id)
                    .cursor_pointer()
                    .text_color(rgb(ACCENT()))
                    .hover(|s| s.text_color(rgb(ACCENT_HOVER())))
                    .child(text)
                    .on_click(cx.listener(move |_, _, _, cx| cx.open_url(&url)))
                    .into_any_element(),
                None => div().child(text).into_any_element(),
            }
        };
        let labelled = |key: &str, value: AnyElement| {
            div()
                .flex()
                .items_center()
                .gap(px(7.))
                .child(div().text_size(px(10.5)).text_color(rgb(MUTED_2())).child(key.to_uppercase()))
                .child(div().text_size(px(12.)).text_color(rgb(TEXT())).child(value))
        };
        let total: u64 = pack.loras.iter().map(|l| l.file.size).sum();
        let summary_card = div()
            .p(px(16.))
            .rounded(px(12.))
            .bg(rgb(RAISED()))
            .border_1()
            .border_color(rgb(BORDER_SOFT()))
            .flex()
            .flex_col()
            .gap(px(14.))
            .child(div().min_w_0().text_size(px(13.5)).line_height(px(21.)).text_color(rgb(ACCENT())).child(pack.summary.clone()))
            .child(div().h(px(1.)).bg(rgb(BORDER_SOFT())))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap_x(px(18.))
                    .gap_y(px(8.))
                    .child(labelled(tr!("autor", "author"), link("pack-author", pack.author.name.clone(), pack.author.url.clone())))
                    .child(spec(tr!("base", "base"), family))
                    .child(spec("LoRAs", pack.loras.len().to_string()))
                    .child(spec(tr!("tamaño", "size"), gb(total)))
                    .child(labelled(tr!("licencia", "license"), link("pack-license", pack.license.name.clone(), pack.license.url.clone()))),
            );

        // the author's showcase images, else one sprite of every LoRA
        let showcase: Vec<(usize, Arc<RenderImage>, FileRef)> =
            pack.previews.iter().enumerate().filter_map(|(i, f)| self.registry.preview(f).map(|im| (i, im, f.clone()))).collect();
        let gallery: Option<AnyElement> = if !showcase.is_empty() {
            const H: f32 = 220.;
            const GAP: f32 = 10.;
            // the width the pack page gives the row; images past it are cut and an arrow leads to them
            const ROOM: f32 = 1150.;
            let widths: Vec<f32> = showcase.iter().map(|(_, im, _)| width_at(im, H)).collect();
            let fits_from = |start: usize| widths[start..].iter().map(|w| w + GAP).sum::<f32>() - GAP <= ROOM;
            let last = (0..widths.len()).find(|&i| fits_from(i)).unwrap_or(widths.len() - 1);
            let start = self.showcase_start.min(last);
            let arrow = |id: &'static str, name: &'static str, step: i32| {
                div().absolute().top(px(H / 2. - 17.)).when(step < 0, |d| d.left(px(8.))).when(step > 0, |d| d.right(px(8.))).child(
                    icon_btn(id, name)
                        .w(px(34.))
                        .h(px(34.))
                        .rounded_full()
                        .bg(rgb(PANEL()))
                        .border_1()
                        .border_color(rgb(BORDER()))
                        .shadow_md()
                        .on_click(cx.listener(move |this, _, _, cx| this.step_showcase(step, last, cx))),
                )
            };
            Some(
                div()
                    .id("pack-showcase")
                    .relative()
                    .w_full()
                    .h(px(H))
                    .overflow_hidden()
                    // the wheel (either axis) walks the row an image at a time
                    .on_scroll_wheel(cx.listener(move |this, ev: &gpui::ScrollWheelEvent, _, cx| {
                        let d = ev.delta.pixel_delta(px(20.));
                        let (dx, dy) = (f32::from(d.x), f32::from(d.y));
                        this.showcase_wheel += -(if dx.abs() > dy.abs() { dx } else { dy });
                        if this.showcase_wheel.abs() >= 60. {
                            let step = this.showcase_wheel.signum() as i32;
                            this.showcase_wheel = 0.;
                            this.step_showcase(step, last, cx);
                        }
                        cx.stop_propagation();
                    }))
                    .child(div().flex().gap(px(GAP)).children(showcase.into_iter().skip(start).map(|(i, im, f)| {
                        let w = width_at(&im, H);
                        div()
                            .id(("showcase", i))
                            .flex_none()
                            .w(px(w))
                            .h(px(H))
                            .rounded(px(10.))
                            .overflow_hidden()
                            .bg(rgb(BG()))
                            .border_1()
                            .border_color(rgb(BORDER_SOFT()))
                            .cursor_pointer()
                            .hover(|s| s.border_color(rgb(ACCENT_DIM())))
                            .child(img(im).size_full().object_fit(ObjectFit::Contain))
                            .on_click(cx.listener(move |this, _, _, cx| this.open_zoom(&f, cx)))
                    })))
                    .when(start > 0, |d| d.child(arrow("showcase-left", "chevron-left", -1)))
                    .when(start < last, |d| d.child(arrow("showcase-right", "chevron-right", 1)))
                    .into_any_element(),
            )
        } else {
            let sprites: Vec<AnyElement> = pack
                .loras
                .iter()
                .enumerate()
                .filter_map(|(i, l)| l.previews.first().map(|f| self.preview_tile(SharedString::from(format!("pack-sprite-{i}")), f, 84., cx)))
                .collect();
            (!sprites.is_empty()).then(|| div().flex().flex_wrap().gap(px(8.)).children(sprites).into_any_element())
        };

        let rows: Vec<AnyElement> = pack.loras.iter().enumerate().map(|(i, l)| self.lora_row(i, pack, l, cx)).collect();
        let all = (!missing.is_empty() && !busy).then(|| {
            let p = pack.clone();
            div()
                .kb("pack-dl-all")
                .h(px(30.))
                .px(px(12.))
                .flex()
                .items_center()
                .gap(px(7.))
                .rounded(px(7.))
                .bg(rgb(ACCENT()))
                .cursor_pointer()
                .hover(|s| s.bg(rgb(ACCENT_HOVER())))
                .child(icon("download").size(px(14.)).text_color(rgb(ACCENT_INK())))
                .child(div().text_size(px(12.)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(ACCENT_INK())).child(if missing.len() == pack.loras.len() {
                    tr!(format!("Descargar todo · {}", gb(missing_bytes)), format!("Download all · {}", gb(missing_bytes)))
                } else {
                    tr!(
                        format!("Descargar las {} restantes · {}", missing.len(), gb(missing_bytes)),
                        format!("Download the other {} · {}", missing.len(), gb(missing_bytes))
                    )
                }))
                .on_click(cx.listener(move |this, _, _, cx| this.install_loras(&p, missing.clone(), cx)))
        });
        let open_folder = library.as_ref().map(|l| pack.install_dir(l)).filter(|d| d.is_dir()).map(|dir| {
            button_i("pack-folder", "folder-open", tr!("Abrir carpeta", "Open folder")).on_click(cx.listener(move |_, _, _, cx| cx.open_with_system(&dir)))
        });
        let section = |t: String| div().text_size(px(14.)).font_weight(FontWeight::SEMIBOLD).text_color(rgb(TEXT())).child(t);
        let loras = div()
            .flex()
            .flex_col()
            .gap(px(8.))
            .child(div().flex().items_center().gap(px(8.)).child(div().flex_1().child(section("LoRAs".into()))).children(open_folder).children(all))
            .children(self.download_progress(&pack_label(pack), cx))
            .child(div().rounded(px(10.)).border_1().border_color(rgb(BORDER_SOFT())).overflow_hidden().children(rows));

        let guide =
            markdown(self.registry.guide(&pack.id).map(|g| hf::blocks(&g)).unwrap_or_default().into_iter().skip_while(|b| matches!(b, Block::Heading(_))));

        div()
            .flex()
            .flex_col()
            .gap(px(16.))
            .child(header)
            .child(summary_card)
            .when_some(gallery, |d, g| d.child(g))
            .child(loras)
            .when(!guide.is_empty(), |d| {
                d.child(section(tr!("Guía de uso", "Usage guide").into())).child(
                    div()
                        .p(px(18.))
                        .rounded(px(12.))
                        .bg(rgb(RAISED()))
                        .border_1()
                        .border_color(rgb(BORDER_SOFT()))
                        .flex()
                        .flex_col()
                        .gap(px(10.))
                        .children(guide),
                )
            })
            .into_any_element()
    }

    /// Opens the browser, on `pack` when given.
    pub(super) fn open_loras(&mut self, pack: Option<String>, cx: &mut Context<Self>) {
        self.registry.request();
        if pack.is_some() {
            self.loras_sel = pack;
        }
        self.showcase_start = 0;
        self.loras_open = true;
        self.hub_open = false;
        cx.notify();
    }

    fn installed_count(&self, pack: &Pack) -> usize {
        self.settings.lora_library().map(|l| pack.loras.iter().filter(|x| pack.installed(&l, x)).count()).unwrap_or(0)
    }

    fn pack_card(&self, i: usize, pack: &Pack, cx: &mut Context<Self>) -> AnyElement {
        let cover = pack.previews.first().or_else(|| pack.loras.iter().find_map(|l| l.previews.first())).and_then(|f| self.registry.preview(f));
        let have = self.installed_count(pack);
        let family = self.model.families.iter().find(|f| f.id == pack.family).map(|f| f.label.clone()).unwrap_or_else(|| pack.family.clone());
        let id = pack.id.clone();
        let status = if have == pack.loras.len() {
            Some(badge("circle-check-big", tr!("instalado", "installed"), BLUE()))
        } else if have > 0 {
            Some(badge("download", &format!("{have}/{}", pack.loras.len()), MUTED()))
        } else {
            None
        };
        div()
            .kb(("lora-card", i))
            .w(px(338.))
            .flex_none()
            .flex()
            .flex_col()
            .rounded(px(12.))
            .bg(rgb(RAISED()))
            .border_1()
            .border_color(rgb(BORDER_SOFT()))
            .overflow_hidden()
            .cursor_pointer()
            .hover(|s| s.border_color(rgb(ACCENT_DIM())))
            .child(
                div().h(px(158.)).w_full().flex().items_center().justify_center().bg(rgb(BG())).border_b_1().border_color(rgb(BORDER_SOFT())).p(px(8.)).child(
                    match cover {
                        Some(im) => img(im).size_full().object_fit(ObjectFit::Contain).into_any_element(),
                        None => icon("layers").size(px(30.)).text_color(rgb(MUTED_2())).into_any_element(),
                    },
                ),
            )
            .child(
                div()
                    .p(px(14.))
                    .flex()
                    .flex_col()
                    .gap(px(6.))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.))
                            .child(avatar(pack.author.huggingface.as_deref().and_then(|u| self.registry.avatar(u)), &pack.author.name, 22.))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .line_clamp(1)
                                    .text_ellipsis()
                                    .text_size(px(14.))
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(rgb(TEXT()))
                                    .child(pack.name.clone()),
                            ),
                    )
                    .child(div().line_clamp(1).text_ellipsis().text_size(px(11.5)).text_color(rgb(MUTED_2())).child(format!(
                        "{} · {} LoRA{} · {}",
                        pack.author.name,
                        pack.loras.len(),
                        if pack.loras.len() == 1 { "" } else { "s" },
                        gb(pack.loras.iter().map(|l| l.file.size).sum())
                    )))
                    .child(
                        div()
                            .h(px(36.))
                            .line_clamp(2)
                            .text_ellipsis()
                            .text_size(px(12.))
                            .line_height(px(18.))
                            .text_color(rgb(MUTED()))
                            .child(pack.summary.clone()),
                    )
                    .child(div().flex().flex_wrap().items_center().gap(px(6.)).child(badge("box", &family, MUTED())).children(status)),
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                this.loras_sel = Some(id.clone());
                this.showcase_start = 0;
                cx.notify();
            }))
            .into_any_element()
    }

    fn filter_chip(&self, id: impl Into<gpui::ElementId>, text: String, on: bool) -> gpui::Stateful<gpui::Div> {
        div()
            .id(id)
            .h(px(28.))
            .px(px(11.))
            .flex()
            .items_center()
            .rounded_full()
            .cursor_pointer()
            .text_size(px(12.))
            .when(on, |d| d.bg(rgb(ACCENT())).text_color(rgb(ACCENT_INK())).font_weight(FontWeight::SEMIBOLD))
            .when(!on, |d| d.bg(rgb(INPUT_BG())).text_color(rgb(MUTED())).border_1().border_color(rgb(BORDER_SOFT())).hover(|s| s.text_color(rgb(TEXT()))))
            .child(text)
    }

    /// The LoRAs tab of the library: the packs as cards with search and filters, or the pack being looked at.
    pub(super) fn loras_body(&mut self, cx: &mut Context<Self>) -> AnyElement {
        self.registry.request();
        let index = self.registry.index();
        let selected = self.loras_sel.as_ref().and_then(|id| index.as_ref()?.packs.iter().find(|p| &p.id == id).cloned());
        let scroll = |content: AnyElement| div().id("loras-body").flex_1().min_h_0().overflow_y_scroll().p(px(22.)).child(content).into_any_element();
        let Some(index) = index else {
            let text = match self.registry.state() {
                crate::registry::State::Failed(e) => tr!(format!("No se pudo leer el registro: {e}"), format!("Could not read the registry: {e}")),
                _ => tr!("Consultando el registro…", "Reading the registry…").into(),
            };
            return scroll(div().p(px(40.)).flex().justify_center().text_size(px(13.)).text_color(rgb(MUTED())).child(text).into_any_element());
        };
        if let Some(pack) = selected {
            return scroll(self.pack_detail(&pack, cx));
        }
        let query = self.loras_query.read(cx).text().to_lowercase();
        let mut families: Vec<String> = index.packs.iter().map(|p| p.family.clone()).collect();
        families.sort();
        families.dedup();
        let label_of = |id: &str| self.model.families.iter().find(|f| f.id == id).map(|f| f.label.clone()).unwrap_or_else(|| id.to_string());
        let fam = self.loras_family.clone();
        let only_installed = self.loras_installed;
        let hit = |p: &Pack| {
            query.is_empty()
                || [&p.name, &p.id, &p.author.name, &p.summary].iter().any(|s| s.to_lowercase().contains(&query))
                || p.tags.iter().any(|t| t.to_lowercase().contains(&query))
                || p.loras.iter().any(|l| l.name.to_lowercase().contains(&query) || l.trigger.as_deref().is_some_and(|t| t.to_lowercase().contains(&query)))
        };
        let packs: Vec<&Pack> = index
            .packs
            .iter()
            .filter(|p| fam.as_ref().is_none_or(|f| &p.family == f))
            .filter(|p| !only_installed || self.installed_count(p) > 0)
            .filter(|p| hit(p))
            .collect();
        let mut chips = vec![self.filter_chip("lf-all", tr!("Todos", "All").into(), fam.is_none()).on_click(cx.listener(|this, _, _, cx| {
            this.loras_family = None;
            cx.notify();
        }))];
        for (i, f) in families.iter().enumerate() {
            let id = f.clone();
            chips.push(self.filter_chip(("lf", i), label_of(f), fam.as_deref() == Some(f.as_str())).on_click(cx.listener(move |this, _, _, cx| {
                this.loras_family = Some(id.clone());
                cx.notify();
            })));
        }
        chips.push(self.filter_chip("lf-installed", tr!("Instalados", "Installed").into(), only_installed).on_click(cx.listener(|this, _, _, cx| {
            this.loras_installed = !this.loras_installed;
            cx.notify();
        })));
        let mut filters = div()
            .px(px(22.))
            .py(px(12.))
            .flex()
            .items_center()
            .gap(px(10.))
            .border_b_1()
            .border_color(rgb(BORDER_SOFT()))
            .child(div().w(px(280.)).child(self.loras_query.clone()))
            .child(div().flex().flex_wrap().gap(px(6.)).children(chips))
            .child(div().flex_1());
        if let Some(url) = crate::registry::web_url() {
            filters = filters.child(
                icon_btn("loras-web", "external-link")
                    .tooltip(tooltip(tr!("Abrir el registro en Hugging Face", "Open the registry on Hugging Face")))
                    .on_click(cx.listener(move |_, _, _, cx| cx.open_url(&url))),
            );
        }
        filters =
            filters.child(icon_btn("loras-refresh", "rotate-ccw").tooltip(tooltip(tr!("Actualizar", "Refresh"))).on_click(cx.listener(|this, _, _, cx| {
                this.registry.refresh();
                cx.notify();
            })));
        let cards: Vec<AnyElement> = packs.iter().enumerate().map(|(i, p)| self.pack_card(i, p, cx)).collect();
        let grid = if cards.is_empty() {
            div()
                .p(px(40.))
                .flex()
                .justify_center()
                .text_size(px(13.))
                .text_color(rgb(MUTED()))
                .child(tr!("Ningún pack coincide.", "No pack matches."))
                .into_any_element()
        } else {
            div().flex().flex_wrap().gap(px(14.)).children(cards).into_any_element()
        };
        div().flex_1().min_h_0().flex().flex_col().child(filters).child(scroll(grid)).into_any_element()
    }

    /// From the pack being looked at back to the grid of packs.
    pub(super) fn library_back(&mut self, cx: &mut Context<Self>) {
        if self.loras_open && self.loras_sel.take().is_some() {
            cx.notify();
        }
    }

    /// The library window: base models and LoRAs as two tabs of one window, so moving between them changes only the
    /// content. Inside a pack a back button leads to the grid (also Esc and the mouse's back button).
    pub(super) fn library_view(&mut self, cx: &mut Context<Self>) -> AnyElement {
        let loras = self.loras_open;
        let pack_name =
            loras.then(|| self.loras_sel.as_ref().and_then(|id| self.registry.index()?.packs.iter().find(|p| &p.id == id).map(|p| p.name.clone()))).flatten();
        let tab = |id: &'static str, glyph: &'static str, text: String, on: bool| {
            div()
                .kb(id)
                .h(px(32.))
                .px(px(14.))
                .flex()
                .items_center()
                .gap(px(7.))
                .rounded(px(8.))
                .cursor_pointer()
                .text_size(px(13.))
                .when(on, |d| d.bg(rgb(RAISED())).text_color(rgb(TEXT())).font_weight(FontWeight::SEMIBOLD))
                .when(!on, |d| d.text_color(rgb(MUTED())).hover(|s| s.text_color(rgb(TEXT())).bg(rgb(HOVER()))))
                .child(icon(glyph).size(px(15.)).text_color(rgb(if on { ACCENT() } else { MUTED_2() })))
                .child(text)
        };
        let packs = self.registry.index().map(|i| i.packs.len());
        let tabs = div()
            .flex()
            .items_center()
            .gap(px(4.))
            .p(px(3.))
            .rounded(px(10.))
            .bg(rgb(BG()))
            .border_1()
            .border_color(rgb(BORDER_SOFT()))
            .child(tab("lib-models", "box", tr!("Modelos", "Models").into(), !loras).on_click(cx.listener(|this, _, _, cx| this.open_hub(None, cx))))
            .child(
                tab("lib-loras", "layers", packs.map(|n| format!("LoRAs · {n}")).unwrap_or_else(|| "LoRAs".into()), loras)
                    // from inside a pack, the tab leads back to the grid
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.loras_sel = None;
                        this.open_loras(None, cx);
                    })),
            );
        let mut top = div().h(px(58.)).flex_none().px(px(14.)).flex().items_center().gap(px(10.)).border_b_1().border_color(rgb(BORDER_SOFT()));
        if let Some(name) = pack_name {
            top = top
                .child(
                    div()
                        .kb("lib-back")
                        .h(px(32.))
                        .pl(px(8.))
                        .pr(px(12.))
                        .flex()
                        .items_center()
                        .gap(px(4.))
                        .rounded(px(8.))
                        .cursor_pointer()
                        .border_1()
                        .border_color(rgb(BORDER_SOFT()))
                        .text_size(px(12.5))
                        .text_color(rgb(TEXT()))
                        .hover(|s| s.bg(rgb(HOVER())))
                        .tooltip(tooltip(tr!("Volver a todos los packs · Esc", "Back to all packs · Esc")))
                        .child(icon("chevron-left").size(px(15.)).text_color(rgb(TEXT())))
                        .child(tr!("Packs", "Packs"))
                        .on_click(cx.listener(|this, _, _, cx| this.library_back(cx))),
                )
                .child(tabs)
                .child(div().flex_1().min_w_0().line_clamp(1).text_ellipsis().text_size(px(12.5)).text_color(rgb(MUTED())).child(name));
        } else {
            top = top.child(tabs).child(div().flex_1());
        }
        top = top.child(icon_btn("lib-close", "x").tooltip(tooltip(tr!("Cerrar · Esc", "Close · Esc"))).on_click(cx.listener(|this, _, _, cx| {
            this.hub_open = false;
            this.loras_open = false;
            cx.notify();
        })));
        let body = if loras { self.loras_body(cx) } else { self.hub_body(cx) };
        let card = div()
            .id("library")
            .occlude()
            .w(px(1200.))
            .h(px(800.))
            .max_w_full()
            .max_h_full()
            .rounded(px(14.))
            .bg(rgb(PANEL()))
            .border_1()
            .border_color(rgb(BORDER()))
            .shadow_lg()
            .flex()
            .flex_col()
            .overflow_hidden()
            .on_mouse_down(gpui::MouseButton::Navigate(gpui::NavigationDirection::Back), cx.listener(|this, _, _, cx| this.library_back(cx)))
            .child(top)
            .child(body);
        self.modal_layer(
            "library-veil",
            card,
            |s, _, _| {
                s.hub_open = false;
                s.loras_open = false;
            },
            cx,
        )
    }
}
