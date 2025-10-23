import tkinter as tk
from tkinter import filedialog, Scale, Frame, Button, Label, messagebox, LabelFrame
from PIL import Image, ImageTk  
import cv2  
import numpy as np

class ImageProcessorApp:
    """
    Kelas utama yang membungkus seluruh fungsionalitas aplikasi.
    """

    def __init__(self, root):
        """
        Konstruktor kelas. Dipanggil saat objek ImageProcessorApp dibuat.
        Menginisialisasi variabel state dan memanggil pembuatan widget.        
        """
        
        # --- Variabel Jendela Utama ---
        self.root = root  
        self.root.title("Aplikasi Pengolahan Citra")
        self.root.geometry("1100x700")

        # --- Variabel Styling GUI ---
        self.BG_COLOR = "#F0F0F0"       
        self.FRAME_BG = "#FFFFFF"      
        self.TITLE_COLOR = "#333333"   
        self.BUTTON_BG = "#E1E1E1"     
        self.BUTTON_ACTIVE_BG = "#C8C8C8" 
        
        self.FONT_BOLD = ("Arial", 12, "bold")    
        self.FONT_NORMAL = ("Arial", 10)          
        
        self.root.configure(bg=self.BG_COLOR)  
        
        # --- Variabel State Gambar ---
        self.original_image = None  
        self.processed_image = None 

        self.base_for_operation = None  

        # --- Variabel Referensi Gambar Tkinter ---
        self.tk_original = None  
        self.tk_processed = None 

        # Memulai pembuatan semua widget GUI
        self.create_widgets()



    def create_widgets(self):
        """
        Membuat dan menata semua elemen GUI (frame, tombol, slider, label)
        di dalam jendela utama.
        """
        
        # --- Sidebar (Panel Kiri) ---
        sidebar_frame = Frame(self.root, width=250, bg=self.BG_COLOR, padx=10, pady=10)
        sidebar_frame.pack(side=tk.LEFT, fill=tk.Y)  
        sidebar_frame.pack_propagate(False) 
        
        Label(sidebar_frame, text="Kontrol Citra", font=("Arial", 16, "bold"), bg=self.BG_COLOR, fg=self.TITLE_COLOR).pack(pady=10)

        # --- Grup Kontrol File ---
        file_group = LabelFrame(sidebar_frame, text="File", font=self.FONT_BOLD, bg=self.BG_COLOR, fg=self.TITLE_COLOR, padx=10, pady=10)
        file_group.pack(fill=tk.X, pady=5) 
        
        self.create_button(file_group, "Muat Citra", self.load_image)
        self.create_button(file_group, "Simpan Citra", self.save_image)
        self.create_button(file_group, "Reset", self.reset_image)

        # --- Grup Operasi Cepat ---
        ops_group = LabelFrame(sidebar_frame, text="Operasi Cepat", font=self.FONT_BOLD, bg=self.BG_COLOR, fg=self.TITLE_COLOR, padx=10, pady=10)
        ops_group.pack(fill=tk.X, pady=5)

        self.create_button(ops_group, "Negatif", self.apply_negative)
        self.create_button(ops_group, "Grayscale", self.apply_grayscale)
        self.create_button(ops_group, "Flip Horizontal", lambda: self.apply_flip(1))
        self.create_button(ops_group, "Flip Vertikal", lambda: self.apply_flip(0))
        self.create_button(ops_group, "Gaussian Blur", self.apply_blur)
        self.create_button(ops_group, "Canny Edge", self.apply_canny_edge)

        # --- Grup Penyesuaian (Slider) ---
        slider_group = LabelFrame(sidebar_frame, text="Penyesuaian", font=self.FONT_BOLD, bg=self.BG_COLOR, fg=self.TITLE_COLOR, padx=10, pady=10)
        slider_group.pack(fill=tk.X, pady=5)

        # Kontrol Kecerahan
        Label(slider_group, text="Kecerahan:", font=self.FONT_NORMAL, bg=self.BG_COLOR).pack(anchor="w")
        self.brightness_slider = Scale(slider_group, from_=-100, to=100, orient=tk.HORIZONTAL, length=200,
                                       bg=self.BG_COLOR, troughcolor="#CCCCCC", relief=tk.FLAT, highlightthickness=0)
        self.brightness_slider.pack(fill=tk.X, pady=(0, 10))
        # 'Binding' event mouse ke fungsi spesifik
        self.brightness_slider.bind("<ButtonPress-1>", self.start_slider_op)  
        self.brightness_slider.bind("<B1-Motion>", self.on_brightness_slide)  
        self.brightness_slider.bind("<ButtonRelease-1>", self.end_brightness_op) 

        # Kontrol Thresholding
        Label(slider_group, text="Threshold:", font=self.FONT_NORMAL, bg=self.BG_COLOR).pack(anchor="w")
        self.thresh_slider = Scale(slider_group, from_=0, to=255, orient=tk.HORIZONTAL, length=200,
                                   bg=self.BG_COLOR, troughcolor="#CCCCCC", relief=tk.FLAT, highlightthickness=0)
        self.thresh_slider.set(128) 
        self.thresh_slider.pack(fill=tk.X)
        self.thresh_slider.bind("<ButtonPress-1>", self.start_slider_op)
        self.thresh_slider.bind("<B1-Motion>", self.on_thresh_slide)
        self.thresh_slider.bind("<ButtonRelease-1>", self.end_thresh_op)

        # --- Area Utama (Panel Kanan) ---
        image_main_frame = Frame(self.root, bg=self.BG_COLOR, pady=10)
        image_main_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True) 
        
        # --- Panel Kiri (Citra Asli) ---
        left_panel_frame = Frame(image_main_frame, bg=self.BG_COLOR, padx=10)
        left_panel_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        Label(left_panel_frame, text="Citra Asli", font=self.FONT_BOLD, bg=self.BG_COLOR, fg=self.TITLE_COLOR).pack(pady=(0, 5))
        
        self.panel_a = Label(left_panel_frame, text="Muat citra untuk memulai...", font=self.FONT_NORMAL,
                             bg=self.FRAME_BG, relief=tk.SUNKEN, borderwidth=1)
        self.panel_a.pack(fill=tk.BOTH, expand=True)

        # --- Panel Kanan (Citra Hasil) ---
        right_panel_frame = Frame(image_main_frame, bg=self.BG_COLOR, padx=10)
        right_panel_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        Label(right_panel_frame, text="Citra Hasil", font=self.FONT_BOLD, bg=self.BG_COLOR, fg=self.TITLE_COLOR).pack(pady=(0, 5))

        self.panel_b = Label(right_panel_frame, text="Hasil olahan akan tampil di sini...", font=self.FONT_NORMAL,
                             bg=self.FRAME_BG, relief=tk.SUNKEN, borderwidth=1)
        self.panel_b.pack(fill=tk.BOTH, expand=True)

    def create_button(self, parent, text, command):
        """
        Fungsi helper (pembantu) untuk membuat tombol dengan gaya yang konsisten.
        """
        btn = Button(parent, text=text, command=command, font=self.FONT_NORMAL, 
                     bg=self.BUTTON_BG, activebackground=self.BUTTON_ACTIVE_BG,
                     relief=tk.RAISED, borderwidth=2)
        btn.pack(fill=tk.X, pady=3, padx=5) 
        return btn

    def check_image_loaded(self):
        """
        Fungsi helper untuk memverifikasi apakah gambar sudah dimuat.
        Mencegah error jika pengguna mengklik tombol operasi sebelum memuat gambar.        
        """
        if self.original_image is None:
            messagebox.showwarning("Peringatan", "Silakan muat citra terlebih dahulu.")
            return False
        return True

    def reset_sliders(self):
        """
        Mengembalikan slider ke posisi default.
        Dipanggil setelah memuat gambar baru atau menekan tombol operasi cepat.
        """
        self.brightness_slider.set(0)
        self.thresh_slider.set(128)

    def load_image(self):
        """
        Membuka dialog "Open File" dan memuat gambar yang dipilih pengguna.
        """
        # Membuka dialog untuk memilih file gambar
        path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp")])
        
        if len(path) > 0: 
            self.original_image = cv2.imread(path)
            
            self.processed_image = self.original_image.copy()
            
            self.display_image(self.original_image, self.panel_a, "tk_original")
            self.display_image(self.processed_image, self.panel_b, "tk_processed")
            
            self.reset_sliders()

    def save_image(self):
        """
        Membuka dialog "Save As" dan menyimpan gambar yang telah diproses.
        """
        if not self.check_image_loaded():  
            return
        
        path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("BMP", "*.bmp")])
        
        if path:  
            try:
                cv2.imwrite(path, self.processed_image)
                messagebox.showinfo("Sukses", f"Citra berhasil disimpan di:\n{path}")
            except Exception as e:
                messagebox.showerror("Error", f"Gagal menyimpan citra: {e}")

    def reset_image(self):
        """
        Mengembalikan gambar olahan (panel kanan) ke kondisi asli.
        """
        if not self.check_image_loaded():
            return
        
        self.processed_image = self.original_image.copy()
        
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        
        self.reset_sliders()

    def display_image(self, image_cv, panel, tk_image_attr):
        """
        Fungsi inti untuk menampilkan array gambar OpenCV di Label Tkinter.        
        """
        panel.update_idletasks()
        panel_width = panel.winfo_width()
        panel_height = panel.winfo_height()

        if panel_width < 50 or panel_height < 50:
             panel_width, panel_height = 400, 400  

        h, w = image_cv.shape[:2]

        if h > panel_height or w > panel_width:
            scale = min(panel_width / w, panel_height / h)
            dim = (int(w * scale), int(h * scale))
            image_cv_resized = cv2.resize(image_cv, dim, interpolation=cv2.INTER_AREA)
        else:
            image_cv_resized = image_cv 

        if len(image_cv_resized.shape) == 2:
            image_rgb = cv2.cvtColor(image_cv_resized, cv2.COLOR_GRAY2RGB)
        else:  
            image_rgb = cv2.cvtColor(image_cv_resized, cv2.COLOR_BGR2RGB)
            
        image_pil = Image.fromarray(image_rgb)
        img_tk = ImageTk.PhotoImage(image_pil)
        
        panel.configure(image=img_tk, text="")
        
        setattr(self, tk_image_attr, img_tk)


    def apply_negative(self):
        """
        Menerapkan efek negatif (inversi warna) pada gambar olahan.
        """
        if not self.check_image_loaded(): return
        self.processed_image = 255 - self.processed_image  
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.reset_sliders()  
        
    def apply_flip(self, flip_code):
        if not self.check_image_loaded(): return
        self.processed_image = cv2.flip(self.processed_image, flip_code)
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.reset_sliders()
        
    def apply_grayscale(self):
        if not self.check_image_loaded(): return
        gray_image = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2GRAY)
        self.processed_image = cv2.cvtColor(gray_image, cv2.COLOR_GRAY2BGR)
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.reset_sliders()

    def apply_blur(self):
        if not self.check_image_loaded(): return
        self.processed_image = cv2.GaussianBlur(self.processed_image, (11, 11), 0)
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.reset_sliders()

    def apply_canny_edge(self):
        if not self.check_image_loaded(): return
        gray_image = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray_image, 100, 200) 
        self.processed_image = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.reset_sliders()

    def start_slider_op(self, event):
        """
        Dipanggil saat slider DITEKAN (<ButtonPress-1>).
        Menyimpan 'snapshot' dari gambar olahan saat ini ke 'self.base_for_operation'.
        """
        if not self.check_image_loaded(): return
        self.base_for_operation = self.processed_image.copy()

    def on_brightness_slide(self, event):
        """
        Dipanggil saat slider DIGESER (<B1-Motion>).
        Memberikan live preview.
        """
        if self.base_for_operation is None: return  
        value = self.brightness_slider.get()
        
        preview_image = self.adjust_brightness(self.base_for_operation, value)
        
        self.display_image(preview_image, self.panel_b, "tk_processed")

    def end_brightness_op(self, event):
        """
        Dipanggil saat slider DILEPAS (<ButtonRelease-1>).
        Menyimpan hasil penyesuaian secara permanen.
        """
        if self.base_for_operation is None: return
        value = self.brightness_slider.get()
        
        self.processed_image = self.adjust_brightness(self.base_for_operation, value)
        
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        
        self.base_for_operation = None
        
        self.brightness_slider.set(0) 

    def adjust_brightness(self, image, value):
        """
        Logika inti penyesuaian kecerahan menggunakan ruang warna HSV.
        """
        value = int(value)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        
        v_new = np.clip(v.astype(int) + value, 0, 255).astype(np.uint8)
        
        final_hsv = cv2.merge((h, s, v_new))
        
        bright_image = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)
        return bright_image

    def on_thresh_slide(self, event):
        """
        Dipanggil saat slider threshold DIGESER (<B1-Motion>).
        Memberikan live preview.
        """
        if self.base_for_operation is None: return
        value = self.thresh_slider.get()
        preview_image = self.adjust_thresholding(self.base_for_operation, value)
        self.display_image(preview_image, self.panel_b, "tk_processed")

    def end_thresh_op(self, event):
        """
        Dipanggil saat slider threshold DILEPAS (<ButtonRelease-1>).
        Menyimpan hasil thresholding secara permanen.
        """
        if self.base_for_operation is None: return
        value = self.thresh_slider.get()
        self.processed_image = self.adjust_thresholding(self.base_for_operation, value)
        self.display_image(self.processed_image, self.panel_b, "tk_processed")
        self.base_for_operation = None

    def adjust_thresholding(self, image, value):
        """
        Logika inti untuk binary thresholding.        
        """
        value = int(value)
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image  
            
        _, binary_image = cv2.threshold(gray_image, value, 255, cv2.THRESH_BINARY)
        
        return cv2.cvtColor(binary_image, cv2.COLOR_GRAY2BGR)



if __name__ == "__main__":
    """
    Bagian utama program.
    """
    
    root = tk.Tk()
    
    app = ImageProcessorApp(root)    
    root.mainloop()
