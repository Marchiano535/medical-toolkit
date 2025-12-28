import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageTk
from skimage.metrics import structural_similarity as ssim
import time
import os

class MedicalImageToolkit:
    def __init__(self, root):
        self.root = root
        self.root.title("Medical Image Toolkit")
        self.root.geometry("1000x650")
        self.root.configure(bg="#F4F4F4")
        
        # Minimum window size
        self.root.minsize(800, 600)

        # --- VARIABEL STATE ---
        self.original_image = None  # Gambar asli (OpenCV)
        self.processed_image = None # Gambar hasil (OpenCV)
        self.zoom_scale = 1.0       # Skala zoom
        self.file_list = []         # List nama file
        self.processing_time = 0    # Waktu pemrosesan
        self.metrics = {"psnr": 0, "ssim": 0}  # Metrik evaluasi
        self.image_position = {"x": 0, "y": 0}  # Posisi gambar di canvas
        
        # Constants
        self.MIN_ZOOM = 0.1
        self.MAX_ZOOM = 10.0
        self.DEFAULT_CANVAS_WIDTH = 600
        self.DEFAULT_CANVAS_HEIGHT = 400

        # --- STYLE KONFIGURASI ---
        self.colors = {
            "header_bg": "#333333",
            "header_fg": "white",
            "btn_bg": "white",
            "btn_fg": "#333",
            "accent": "#4CAF50" # Hijau untuk save
        }
        self.font_header = ("Arial", 18, "bold")
        self.font_btn = ("Arial", 10)

        self._setup_ui()

    def _setup_ui(self):
        # 1. HEADER
        header_frame = tk.Frame(self.root, bg=self.colors["header_bg"], height=60)
        header_frame.pack(fill=tk.X, side=tk.TOP)
        tk.Label(header_frame, text="Medical Image Toolkit", 
                 bg=self.colors["header_bg"], fg=self.colors["header_fg"], 
                 font=self.font_header).pack(pady=15, padx=20, anchor="w")

        # 2. MAIN CONTENT AREA (SPLIT KIRI & KANAN)
        content_frame = tk.Frame(self.root, bg="#F4F4F4")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        # --- PANEL KIRI (Upload & List) ---
        left_panel = tk.Frame(content_frame, bg="#F4F4F4", width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20))

        # Area "Drag & Drop" (Simulasi dengan Button besar)
        self.upload_btn = tk.Button(left_panel, text="\n\nDrag & Drop Image\n(Click to Browse)\n\n", 
                                    command=self.load_image, bg="#E0E0E0", relief="groove", bd=2,
                                    font=("Arial", 12), cursor="hand2")
        self.upload_btn.pack(fill=tk.X, pady=(0, 10))

        # File List Box
        self.listbox_files = tk.Listbox(left_panel, height=8, borderwidth=0, bg="#E0E0E0", highlightthickness=0)
        self.listbox_files.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        # ROI Info Panel
        roi_frame = tk.LabelFrame(left_panel, text="ROI & Metrics Info", bg="#F4F4F4", font=("Arial", 10, "bold"))
        roi_frame.pack(fill=tk.X, pady=(10, 0))
        self.lbl_metrics = tk.Label(roi_frame, text="No metrics yet", bg="#F4F4F4", justify=tk.LEFT, anchor="w", font=("Arial", 9))
        self.lbl_metrics.pack(padx=10, pady=10, fill=tk.X)

        # --- PANEL KANAN (Image Display) ---
        right_panel = tk.Frame(content_frame, bg="#F4F4F4")
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Canvas Gambar dengan Scrollbar
        self.canvas_frame = tk.Frame(right_panel, bg="#000", bd=2, relief="sunken")
        self.canvas_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Scrollbars
        self.h_scrollbar = tk.Scrollbar(self.canvas_frame, orient=tk.HORIZONTAL)
        self.h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.v_scrollbar = tk.Scrollbar(self.canvas_frame, orient=tk.VERTICAL)
        self.v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Canvas dengan scrollbar
        self.canvas = tk.Canvas(self.canvas_frame, bg="#333", 
                               xscrollcommand=self.h_scrollbar.set,
                               yscrollcommand=self.v_scrollbar.set)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.h_scrollbar.config(command=self.canvas.xview)
        self.v_scrollbar.config(command=self.canvas.yview)
        
        # Label untuk placeholder text
        self.canvas.create_text(300, 200, text="No Image Loaded", fill="white", font=("Arial", 14), tags="placeholder")

        # Kontrol Slider & Zoom
        control_sub_frame = tk.Frame(right_panel, bg="#F4F4F4")
        control_sub_frame.pack(fill=tk.X)

        # Slider "Original - Enhanced"
        tk.Label(control_sub_frame, text="Original", bg="#F4F4F4").pack(side=tk.LEFT)
        self.slider_compare = tk.Scale(control_sub_frame, from_=0, to=100, orient=tk.HORIZONTAL, 
                                       showvalue=0, bg="#F4F4F4", highlightthickness=0, command=self.update_blend)
        self.slider_compare.set(0) # Default ke Original
        self.slider_compare.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=10)
        tk.Label(control_sub_frame, text="Enhanced", bg="#F4F4F4").pack(side=tk.LEFT)

        # Zoom Buttons
        tk.Button(control_sub_frame, text="Zoom +", command=lambda: self.zoom(0.1)).pack(side=tk.LEFT, padx=(20, 5))
        tk.Button(control_sub_frame, text="Zoom -", command=lambda: self.zoom(-0.1)).pack(side=tk.LEFT, padx=5)
        tk.Button(control_sub_frame, text="Fit Window", command=self.fit_to_window).pack(side=tk.LEFT, padx=5)
        tk.Button(control_sub_frame, text="Actual Size", command=self.actual_size).pack(side=tk.LEFT, padx=5)

        # 3. BOTTOM ACTION BAR (Tombol Proses)
        bottom_frame = tk.Frame(self.root, bg="#F4F4F4")
        bottom_frame.pack(fill=tk.X, side=tk.BOTTOM, padx=20, pady=20)

        # Helper untuk membuat tombol seragam
        def create_btn(text, cmd, color="white"):
            return tk.Button(bottom_frame, text=text, command=cmd, bg=color, 
                             font=self.font_btn, height=2, width=15, relief="raised")

        # Row 1: Noise Removal
        row1 = tk.Frame(bottom_frame, bg="#F4F4F4")
        row1.pack(fill=tk.X, pady=(0, 5))
        create_btn("Median Filter", self.action_median_filter).pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True, in_=row1)
        create_btn("Gaussian Filter", self.action_gaussian_filter).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True, in_=row1)

        # Row 2: Contrast Enhancement
        row2 = tk.Frame(bottom_frame, bg="#F4F4F4")
        row2.pack(fill=tk.X, pady=5)
        create_btn("Histogram EQ", self.action_histogram_eq).pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True, in_=row2)
        create_btn("CLAHE", self.action_clahe).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True, in_=row2)

        # Row 3: Segmentation
        row3 = tk.Frame(bottom_frame, bg="#F4F4F4")
        row3.pack(fill=tk.X, pady=5)
        create_btn("Otsu Threshold", self.action_otsu).pack(side=tk.LEFT, padx=(0, 5), fill=tk.X, expand=True, in_=row3)
        create_btn("Region Growing", self.action_region_growing).pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True, in_=row3)

        # Row 4: Save
        create_btn("Save Result", self.save_image, color="#4CAF50").pack(side=tk.LEFT, pady=(5, 0), fill=tk.X, expand=True)

    # --- LOGIKA APLIKASI ---
    
    def _validate_image_loaded(self):
        """Helper method to validate if image is loaded"""
        if self.original_image is None:
            messagebox.showwarning("Warning", "Please load an image first!")
            return False
        return True

    def load_image(self):
        """Load image file and initialize display"""
        path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.jpg *.png *.jpeg *.bmp *.tif *.tiff")]
        )
        if not path:
            return
            
        try:
            # Load as Grayscale
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            
            if img is None:
                messagebox.showerror("Error", "Failed to load image. File may be corrupted.")
                return
                
            # Update state
            self.original_image = img
            self.processed_image = img.copy()
            
            # Update file list
            filename = os.path.basename(path)
            self.file_list.append(filename)
            self.listbox_files.insert(tk.END, f"• {filename}")
            
            # Reset UI state
            self.slider_compare.set(0)
            self.zoom_scale = 1.0
            self.update_roi_info("Image loaded successfully")
            
            # Auto fit to window
            self.root.after(100, self.fit_to_window)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
            self.original_image = None
            self.processed_image = None

    def display_image(self):
        """Display blended image on canvas with zoom and centering"""
        if self.original_image is None:
            return

        try:
            # 1. Blend original and processed based on slider
            alpha = self.slider_compare.get() / 100.0
            blended = cv2.addWeighted(
                self.processed_image, alpha, 
                self.original_image, 1 - alpha, 0
            )
            
            # 2. Apply zoom
            h, w = blended.shape
            new_w = max(1, int(w * self.zoom_scale))
            new_h = max(1, int(h * self.zoom_scale))
            resized = cv2.resize(blended, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
            
            # 3. Convert to Tkinter format
            img_pil = Image.fromarray(resized)
            img_tk = ImageTk.PhotoImage(img_pil)

            # 4. Get canvas dimensions
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            # Use default if not rendered yet
            if canvas_width <= 1:
                canvas_width = self.DEFAULT_CANVAS_WIDTH
            if canvas_height <= 1:
                canvas_height = self.DEFAULT_CANVAS_HEIGHT
            
            # Calculate center position
            center_x = canvas_width // 2
            center_y = canvas_height // 2
            
            # Store image position for coordinate calculations
            self.image_position = {
                "x": center_x,
                "y": center_y,
                "width": new_w,
                "height": new_h
            }
            
            # 5. Update canvas
            self.canvas.delete("all")
            self.canvas.create_image(center_x, center_y, anchor=tk.CENTER, 
                                    image=img_tk, tags="image")
            self.canvas.image = img_tk  # Keep reference
            
            # Configure scroll region
            x1 = center_x - new_w // 2
            y1 = center_y - new_h // 2
            x2 = center_x + new_w // 2
            y2 = center_y + new_h // 2
            self.canvas.config(scrollregion=(x1, y1, x2, y2))
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {str(e)}") 

    def update_blend(self, val):
        """Dipanggil saat slider digeser"""
        self.display_image()

    def zoom(self, factor):
        """Adjust zoom level"""
        if not self._validate_image_loaded():
            return
            
        self.zoom_scale += factor
        self.zoom_scale = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom_scale))
        self.display_image()
    
    def fit_to_window(self):
        """Auto-fit gambar ke ukuran canvas"""
        if not self._validate_image_loaded():
            return
        
        # Get canvas dimensions
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        # Use defaults if not rendered yet
        if canvas_width <= 1:
            canvas_width = self.DEFAULT_CANVAS_WIDTH
        if canvas_height <= 1:
            canvas_height = self.DEFAULT_CANVAS_HEIGHT
        
        # Calculate fit ratio
        img_height, img_width = self.original_image.shape
        width_ratio = canvas_width / img_width
        height_ratio = canvas_height / img_height
        
        # Use smaller ratio with margin
        self.zoom_scale = min(width_ratio, height_ratio) * 0.95
        self.zoom_scale = max(self.MIN_ZOOM, min(self.MAX_ZOOM, self.zoom_scale))
        
        self.display_image()
    
    def actual_size(self):
        """Kembalikan ke ukuran asli (100%)"""
        if not self._validate_image_loaded():
            return
            
        self.zoom_scale = 1.0
        self.display_image()

    # --- ALGORITMA PEMROSESAN (Sesuai Laporan) ---
    
    def _process_image(self, process_func, process_name, calculate_metrics=True):
        """Helper method for image processing workflow"""
        if not self._validate_image_loaded():
            return None
            
        try:
            start_time = time.time()
            result = process_func()
            self.processing_time = time.time() - start_time
            
            if result is not None:
                self.processed_image = result
                
                if calculate_metrics:
                    self.calculate_metrics()
                    
                self.slider_compare.set(100)
                self.display_image()
                
                return result
        except Exception as e:
            messagebox.showerror("Error", f"{process_name} failed: {str(e)}")
            return None

    def action_median_filter(self):
        """Median Filter - Cocok untuk salt-and-pepper noise"""
        result = self._process_image(
            lambda: cv2.medianBlur(self.original_image, 5),
            "Median Filter"
        )
        if result is not None:
            messagebox.showinfo("Success", 
                f"Median Filter applied\nTime: {self.processing_time:.3f}s")

    def action_gaussian_filter(self):
        """Gaussian Filter - Menghaluskan dan mengurangi noise intensitas rendah"""
        result = self._process_image(
            lambda: cv2.GaussianBlur(self.original_image, (5, 5), 0),
            "Gaussian Filter"
        )
        if result is not None:
            messagebox.showinfo("Success", 
                f"Gaussian Filter applied\nTime: {self.processing_time:.3f}s")

    def action_histogram_eq(self):
        """Histogram Equalization - Meningkatkan kontras global"""
        result = self._process_image(
            lambda: cv2.equalizeHist(self.original_image),
            "Histogram Equalization"
        )
        if result is not None:
            messagebox.showinfo("Success", 
                f"Histogram Equalization applied\nTime: {self.processing_time:.3f}s")

    def action_clahe(self):
        """CLAHE - Contrast Limited Adaptive Histogram Equalization"""
        def apply_clahe():
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            return clahe.apply(self.original_image)
            
        result = self._process_image(apply_clahe, "CLAHE")
        if result is not None:
            messagebox.showinfo("Success", 
                f"CLAHE applied\nTime: {self.processing_time:.3f}s")

    def action_otsu(self):
        """Otsu Thresholding - Segmentasi otomatis berdasarkan threshold optimal"""
        if not self._validate_image_loaded():
            return
            
        try:
            start_time = time.time()
            blur = cv2.GaussianBlur(self.original_image, (5, 5), 0)
            threshold_value, self.processed_image = cv2.threshold(
                blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            self.processing_time = time.time() - start_time
            
            # Calculate ROI statistics
            roi_pixels = np.sum(self.processed_image == 255)
            total_pixels = self.processed_image.size
            roi_percentage = (roi_pixels / total_pixels) * 100
            
            # Update UI
            info_text = (
                f"Otsu Threshold: {threshold_value:.1f}\n"
                f"ROI Area: {roi_percentage:.2f}%\n"
                f"Time: {self.processing_time:.3f}s"
            )
            self.update_roi_info(info_text)
            self.slider_compare.set(100)
            self.display_image()
            
            messagebox.showinfo("Success", 
                f"Otsu Thresholding applied\nThreshold: {threshold_value:.1f}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Otsu Thresholding failed: {str(e)}")

    def action_region_growing(self):
        """Region Growing - Klik pada area untuk menumbuhkan region berdasarkan intensitas"""
        if not self._validate_image_loaded():
            return
        
        messagebox.showinfo("Info", 
            "Click on the image to select seed point for Region Growing")
        
        # Bind mouse click event
        self.canvas.bind("<Button-1>", self.on_seed_click)
    
    def on_seed_click(self, event):
        """Handle seed point selection for region growing"""
        if self.original_image is None:
            return
        
        try:
            # Get canvas position with scrolling
            canvas_x = self.canvas.canvasx(event.x)
            canvas_y = self.canvas.canvasy(event.y)
            
            # Convert from canvas coordinates to image coordinates
            # Account for image being centered
            img_x = int((canvas_x - self.image_position["x"] + 
                        self.image_position["width"] // 2) / self.zoom_scale)
            img_y = int((canvas_y - self.image_position["y"] + 
                        self.image_position["height"] // 2) / self.zoom_scale)
            
            # Validate coordinates
            h, w = self.original_image.shape
            if not (0 <= img_x < w and 0 <= img_y < h):
                messagebox.showerror("Error", "Click inside the image area!")
                self.canvas.unbind("<Button-1>")
                return
            
            # Apply region growing
            start_time = time.time()
            self.processed_image = self._region_growing(
                self.original_image, (img_y, img_x), threshold=10
            )
            self.processing_time = time.time() - start_time
            
            # Calculate ROI statistics
            roi_pixels = np.sum(self.processed_image == 255)
            total_pixels = self.processed_image.size
            roi_percentage = (roi_pixels / total_pixels) * 100
            
            # Update UI
            info_text = (
                f"Seed: ({img_x}, {img_y})\n"
                f"ROI Area: {roi_percentage:.2f}%\n"
                f"Time: {self.processing_time:.3f}s"
            )
            self.update_roi_info(info_text)
            self.slider_compare.set(100)
            self.display_image()
            
        except Exception as e:
            messagebox.showerror("Error", f"Region Growing failed: {str(e)}")
        finally:
            # Always unbind event
            self.canvas.unbind("<Button-1>")
    
    def _region_growing(self, img, seed, threshold=10):
        """Region Growing Algorithm with 4-connectivity"""
        h, w = img.shape
        segmented = np.zeros_like(img)
        visited = np.zeros((h, w), dtype=bool)
        
        seed_y, seed_x = seed
        seed_value = img[seed_y, seed_x]
        stack = [seed]
        visited[seed_y, seed_x] = True
        
        # 4-connected neighbors: up, down, left, right
        neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        while stack:
            y, x = stack.pop()
            segmented[y, x] = 255
            
            # Check neighbors
            for dy, dx in neighbors:
                ny, nx = y + dy, x + dx
                
                # Validate bounds and check if not visited
                if (0 <= ny < h and 0 <= nx < w and 
                    not visited[ny, nx] and
                    abs(int(img[ny, nx]) - int(seed_value)) < threshold):
                    stack.append((ny, nx))
                    visited[ny, nx] = True
        
        return segmented

    def calculate_metrics(self):
        """Menghitung PSNR dan SSIM antara original dan processed image"""
        if self.original_image is None or self.processed_image is None:
            return
        
        try:
            # Ensure both images have the same shape
            if self.original_image.shape != self.processed_image.shape:
                self.update_roi_info("Metrics unavailable (shape mismatch)")
                return
            
            # Calculate PSNR
            mse = np.mean(
                (self.original_image.astype(float) - 
                 self.processed_image.astype(float)) ** 2
            )
            
            if mse == 0:
                self.metrics["psnr"] = 100.0  # Identical images
            else:
                max_pixel = 255.0
                self.metrics["psnr"] = 20 * np.log10(max_pixel / np.sqrt(mse))
            
            # Calculate SSIM
            self.metrics["ssim"] = ssim(self.original_image, self.processed_image)
            
            # Update display
            metrics_text = (
                f"PSNR: {self.metrics['psnr']:.2f} dB\n"
                f"SSIM: {self.metrics['ssim']:.4f}\n"
                f"Time: {self.processing_time:.3f}s"
            )
            self.update_roi_info(metrics_text)
            
        except Exception as e:
            self.update_roi_info(f"Metrics calculation failed: {str(e)}")
    
    def update_roi_info(self, text):
        """Update ROI info panel"""
        self.lbl_metrics.config(text=text)

    def save_image(self):
        """Save processed image to file"""
        if self.processed_image is None:
            messagebox.showwarning("Warning", "No processed image to save!")
            return
            
        try:
            path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[
                    ("PNG files", "*.png"),
                    ("JPEG files", "*.jpg *.jpeg"),
                    ("BMP files", "*.bmp"),
                    ("TIFF files", "*.tif *.tiff")
                ]
            )
            
            if path:
                success = cv2.imwrite(path, self.processed_image)
                if success:
                    messagebox.showinfo("Success", 
                        f"Image saved successfully to:\n{os.path.basename(path)}")
                else:
                    messagebox.showerror("Error", "Failed to save image")
                    
        except Exception as e:
            messagebox.showerror("Error", f"Failed to save image: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = MedicalImageToolkit(root)
    root.mainloop()