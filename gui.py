import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import main as ip

MAX_SIDE = 700

TABS = [
    {"key": "gray", "title": "Skala szarości", "widgets": []},
    {"key": "thresh", "title": "Binaryzacja progowa", "widgets": [
        ("scale", "threshold", "Próg", 0, 255, 128, 1, None),
    ]},
    {"key": "otsu", "title": "Binaryzacja Otsu", "widgets": []},
    {"key": "edges", "title": "Krawędzie", "widgets": [
        ("combo", "edge_method", "Metoda", ["Sobel", "Canny"]),
        ("scale", "canny_sigma", "Sigma rozmycia", 0.5, 5.0, 1.4, 0.1, ("edge_method", "Canny")),
        ("scale", "canny_low", "Próg niski (ułamek maks.)", 0.01, 0.5, 0.10, 0.01, ("edge_method", "Canny")),
        ("scale", "canny_high", "Próg wysoki (ułamek maks.)", 0.05, 0.9, 0.20, 0.01, ("edge_method", "Canny")),
    ]},
    {"key": "noise", "title": "Zaszumianie", "widgets": [
        ("combo", "noise_method", "Rodzaj szumu", ["Gaussowski", "Pieprz i sól", "Poissona"]),
        ("scale", "g_sigma", "Sigma szumu", 1, 100, 20, 1, ("noise_method", "Gaussowski")),
        ("scale", "sp_amount", "Ilość zepsutych pikseli", 0.01, 0.5, 0.05, 0.01, ("noise_method", "Pieprz i sól")),
        ("scale", "po_peak", "Peak (mały = silny szum)", 1, 255, 30, 1, ("noise_method", "Poissona")),
    ]},
    {"key": "denoise", "title": "Odszumianie", "widgets": [
        ("combo", "den_method", "Filtr", ["Uśredniający", "Gaussowski", "Medianowy"]),
        ("scale", "mean_size", "Rozmiar okna", 3, 15, 3, 2, ("den_method", "Uśredniający")),
        ("scale", "gauss_size", "Rozmiar okna", 3, 15, 5, 2, ("den_method", "Gaussowski")),
        ("scale", "gauss_sigma", "Sigma", 0.3, 5.0, 1.0, 0.1, ("den_method", "Gaussowski")),
        ("scale", "med_size", "Rozmiar okna", 3, 15, 3, 2, ("den_method", "Medianowy")),
    ]},
]


def make_photo(arr, max_w, max_h):
    h, w = arr.shape[:2]
    scale = min(max_w / w, max_h / h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    ys = np.minimum((np.arange(new_h) / scale).astype(int), h - 1)
    xs = np.minimum((np.arange(new_w) / scale).astype(int), w - 1)
    small = arr[ys][:, xs]
    if small.ndim == 2:
        small = np.stack([small] * 3, axis=2)
    header = f"P6 {new_w} {new_h} 255\n".encode()
    return tk.PhotoImage(data=header + np.ascontiguousarray(small).tobytes(), format="PPM")


def to_gray(img):
    return ip.grayscale_array(img) if img.ndim == 3 else img


class App:
    def __init__(self, root):
        self.root = root
        root.title("Przetwarzanie obrazu")
        root.geometry("1280x740")

        self.reference = None
        self.base = None
        self.history = []
        self.preview = None
        self.otsu_info = None
        self.photos = {}
        self.vars = {}
        self.conditional = []
        self._after_id = None

        self.metric_var = tk.StringVar(value="")

        self._build_top_bar()
        self._build_main()
        self._build_status()

    def _build_top_bar(self):
        bar = ttk.Frame(self.root, padding=6)
        bar.pack(fill="x")
        ttk.Button(bar, text="Wczytaj obraz…", command=self.load_image).pack(side="left", padx=2)
        ttk.Button(bar, text="Zastosuj", command=self.apply).pack(side="left", padx=2)
        ttk.Button(bar, text="Zapisz na dysk…", command=self.save_to_disk).pack(side="left", padx=2)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Button(bar, text="Reset", command=self.reset).pack(side="left", padx=2)

    def _build_main(self):
        main = ttk.Frame(self.root)
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, padding=4, width=190)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        self.tab_index = tk.IntVar(value=0)
        self.tab_frames = []
        tabs_bar = ttk.Frame(left)
        tabs_bar.pack(fill="x")
        content = ttk.Frame(left, padding=(0, 8, 0, 0))
        content.pack(fill="both", expand=True)
        for i, tab in enumerate(TABS):
            ttk.Radiobutton(tabs_bar, text=tab["title"], variable=self.tab_index, value=i,
                            style="Toolbutton", command=self.on_tab_changed).pack(fill="x", pady=1)
            self.tab_frames.append(self._build_tab(content, tab))
        self.on_tab_changed(preview=False)

        right = ttk.Frame(main, padding=6)
        right.pack(side="left", fill="both", expand=True)
        right.columnconfigure(0, weight=1)
        right.columnconfigure(1, weight=1)
        right.rowconfigure(0, weight=1)

        self.canvases = {}
        for col, (key, title) in enumerate((("before", "Przed"), ("after", "Po"))):
            frame = ttk.LabelFrame(right, text=title)
            frame.grid(row=0, column=col, sticky="nsew", padx=3)
            canvas = tk.Canvas(frame, bg="#2b2b2b", highlightthickness=0)
            canvas.pack(fill="both", expand=True)
            canvas.bind("<Configure>", lambda e: self.redraw_images())
            self.canvases[key] = canvas

    def on_tab_changed(self, preview=True):
        for i, frame in enumerate(self.tab_frames):
            if i == self.tab_index.get():
                frame.pack(fill="x")
            else:
                frame.pack_forget()
        if preview:
            self.schedule_preview(delay=10)

    def _build_tab(self, parent, tab):
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        self.vars[tab["key"]] = {}

        for row, w in enumerate(tab["widgets"]):
            holder = ttk.Frame(frame)
            holder.grid(row=row, column=0, sticky="ew", pady=2)
            if w[0] == "combo":
                _, key, label, values = w
                var = tk.StringVar(value=values[0])
                ttk.Label(holder, text=label).pack(anchor="w")
                box = ttk.Combobox(holder, textvariable=var, values=values, state="readonly")
                box.pack(fill="x")
                box.bind("<<ComboboxSelected>>", lambda e: self._on_combo())
                self.vars[tab["key"]][key] = var
            else:
                _, key, label, lo, hi, default, step, cond = w
                var = tk.DoubleVar(value=default)
                ttk.Label(holder, text=label).pack(anchor="w")
                tk.Scale(holder, from_=lo, to=hi, resolution=step, orient="horizontal", length=160,
                         variable=var, command=lambda v: self.schedule_preview()).pack(fill="x")
                self.vars[tab["key"]][key] = var
                if cond:
                    self.conditional.append((holder, tab["key"], cond[0], cond[1]))

        if tab["key"] == "otsu":
            self.hist_canvas = tk.Canvas(frame, width=180, height=120, bg="white", highlightthickness=1,
                                         highlightbackground="#999")
            self.hist_canvas.grid(row=len(tab["widgets"]), column=0, pady=8)
        self._update_visibility()
        return frame

    def _build_status(self):
        status = ttk.Frame(self.root, padding=6)
        status.pack(fill="x", side="bottom")
        ttk.Label(status, textvariable=self.metric_var, font=("TkDefaultFont", 10, "bold")).pack(anchor="w")

    def _update_visibility(self):
        for holder, tab_key, combo_key, value in self.conditional:
            if self.vars[tab_key][combo_key].get() == value:
                holder.grid()
            else:
                holder.grid_remove()

    def _on_combo(self):
        self._update_visibility()
        self.schedule_preview(delay=10)

    @property
    def current(self):
        if self.history:
            return self.history[-1][1]
        return self.base

    def current_tab_key(self):
        return TABS[self.tab_index.get()]["key"]

    def params(self, tab_key):
        return {k: v.get() for k, v in self.vars[tab_key].items()}

    def run(self, tab_key, img, p):
        if tab_key == "gray":
            return to_gray(img).copy(), "Skala szarości"

        if tab_key == "thresh":
            t = int(p["threshold"])
            return ip.threshold_array(to_gray(img), t), f"Próg {t}"

        if tab_key == "otsu":
            gray = to_gray(img)
            t, hist = ip.get_otsu_threshold(gray)
            self.otsu_info = (hist, int(t))
            return ip.threshold_array(gray, t), f"Otsu (próg {int(t)})"

        if tab_key == "edges":
            gray = to_gray(img)
            if p["edge_method"] == "Sobel":
                strength, _, _ = ip.sobel(gray)
                scaled = strength / max(strength.max(), 1e-9) * 255
                return np.clip(scaled, 0, 255).astype(np.uint8), "Sobel"
            high = float(p["canny_high"])
            low = min(float(p["canny_low"]), high)
            sigma = float(p["canny_sigma"])
            return ip.canny(gray, low_ratio=low, high_ratio=high, sigma=sigma), \
                f"Canny (σ={sigma:.1f}, {low:.2f}/{high:.2f})"

        if tab_key == "noise":
            m = p["noise_method"]
            if m == "Gaussowski":
                s = float(p["g_sigma"])
                return ip.add_gaussian_noise(to_gray(img), sigma=s), f"Szum gauss. (σ={s:g})"
            if m == "Pieprz i sól":
                a = float(p["sp_amount"])
                return ip.add_salt_and_pepper_noise(to_gray(img), amount=a), \
                    f"Pieprz i sól ({a:.2f})"
            peak = float(p["po_peak"])
            return ip.add_poisson_noise(to_gray(img), peak=peak), f"Szum Poissona (peak={peak:g})"

        if tab_key == "denoise":
            m = p["den_method"]
            if m == "Uśredniający":
                n = int(p["mean_size"])
                return ip.mean_filter(to_gray(img), size=n), f"Filtr uśredn. ({n}x{n})"
            if m == "Gaussowski":
                n, s = int(p["gauss_size"]), float(p["gauss_sigma"])
                return ip.gaussian_filter(to_gray(img), size=n, sigma=s), \
                    f"Filtr gauss. ({n}x{n}, σ={s:.1f})"
            n = int(p["med_size"])
            return ip.median_filter(to_gray(img), size=n), f"Filtr median. ({n}x{n})"

        raise ValueError(tab_key)

    def schedule_preview(self, delay=250):
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
        self._after_id = self.root.after(delay, self.compute_preview)

    def compute_preview(self):
        self._after_id = None
        if self.base is None:
            return
        tab_key = self.current_tab_key()
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            result, label = self.run(tab_key, self.current, self.params(tab_key))
            self.preview = (result, label)
            self.metric_var.set(self.metrics_text(result))
            if tab_key == "otsu":
                self.draw_histogram()
        except Exception as exc:
            self.preview = None
            self.metric_var.set(f"Błąd: {exc}")
        finally:
            self.root.config(cursor="")
        self.redraw_images()

    def metrics_text(self, result):
        ref = self.reference
        if ref.ndim == 3 and result.ndim == 2:
            ref = ip.grayscale_array(ref)
        if ref.shape != result.shape:
            return ""
        return f"MSE = {ip.mse(ref, result):.2f}   PSNR = {ip.psnr(ref, result):.2f} dB"

    def draw_histogram(self):
        c = self.hist_canvas
        c.delete("all")
        if self.otsu_info is None:
            return
        hist, t = self.otsu_info
        x0, base, height, k = 12, 98, 85, 0.6
        top = max(hist.max(), 1)
        for i, v in enumerate(hist):
            c.create_line(x0 + i * k, base, x0 + i * k, base - v / top * height, fill="#555")
        c.create_line(x0 + t * k, base + 3, x0 + t * k, base - height - 3, fill="red", width=2)
        c.create_text(x0, base + 12, text="0")
        c.create_text(x0 + 255 * k, base + 12, text="255")
        c.create_text(x0 + min(max(t, 30), 225) * k, 8, text=f"próg Otsu = {t}", fill="red")

    def redraw_images(self):
        if self.base is None:
            return
        after = self.preview[0] if self.preview else None
        for key, arr in (("before", self.current), ("after", after)):
            canvas = self.canvases[key]
            canvas.delete("all")
            if arr is None:
                continue
            cw, ch = max(canvas.winfo_width(), 50), max(canvas.winfo_height(), 50)
            photo = make_photo(arr, cw - 4, ch - 4)
            self.photos[key] = photo
            canvas.create_image(cw // 2, ch // 2, image=photo)

    def apply(self):
        if self.base is None or self.preview is None:
            return
        result, label = self.preview
        self.history.append((label, result))
        self.compute_preview()

    def reset(self):
        if self.base is None:
            return
        self.history.clear()
        self.compute_preview()

    def load_image(self):
        path = filedialog.askopenfilename(
            title="Wybierz obraz",
            filetypes=[
                ("Obrazy", ("*.png", "*.jpg", "*.jpeg", "*.jfif", "*.bmp", "*.tif", "*.tiff")),
                ("Wszystkie pliki", "*.*"),
            ])
        if not path:
            return
        try:
            arr = ip.transform_image_to_array(path)
        except Exception as exc:
            messagebox.showerror(
                "Nie udało się wczytać",
                f"{exc}\n\nPNG działa od razu. Inne formaty (JPG, BMP...) wymagają zainstalowanego Pillow "
                f"(pip install pillow) - matplotlib używa go do ich wczytania.")
            return

        step = max(1, math.ceil(max(arr.shape[:2]) / MAX_SIDE))
        if step > 1:
            arr = arr[::step, ::step]
        arr = np.ascontiguousarray(arr)

        self.reference = arr.copy()
        self.base = arr.copy()
        self.history.clear()
        self.otsu_info = None
        self.compute_preview()
        if step > 1:
            self.metric_var.set(self.metric_var.get())

    def save_to_disk(self):
        if self.base is None:
            return
        path = filedialog.asksaveasfilename(
            title="Zapisz obraz", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        if not path:
            return
        img = self.current
        try:
            if img.ndim == 2:
                plt.imsave(path, img, cmap="gray", vmin=0, vmax=255)
            else:
                plt.imsave(path, img)
        except Exception as exc:
            messagebox.showerror("Błąd zapisu", str(exc))
            return
        messagebox.showinfo("Zapisano", f"Zapisano: {path}")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
