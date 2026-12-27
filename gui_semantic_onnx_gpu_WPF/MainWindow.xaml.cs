using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.Win32;
using OpenCvSharp;
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Threading;
using Window = System.Windows.Window; // OpenCvSharp also has a "Window" class

namespace gui_semantic_onnx_gpu_WPF
{
    // ALL application logic lives in this single file (App + MainWindow).
    public partial class App : Application { }

    public partial class MainWindow : Window
    {
        // ---------- Palettes (0xRRGGBB). Index 0 = background (never painted) ----------
        private static readonly uint[] Classic = { 0x000000, 0xFF9900, 0x99FF66, 0x99CC00, 0x66FFFF, 0xCCFFFF, 0x0099FF, 0xFF66FF, 0x330066, 0xFFCCFF, 0xFF0066 };
        private static uint[] SwapRB(uint[] p) => p.Select(c => ((c & 0xFF) << 16) | (c & 0xFF00) | ((c >> 16) & 0xFF)).ToArray();
        private static readonly uint[][] Palettes =
        {
            Classic,                 // 0: same palette as the original WinForms app
            SwapRB(Classic),         // 1: classic with R and B swapped
            new uint[] { 0x000000, 0xFF595E, 0xFFCA3A, 0x8AC926, 0x1982C4, 0x6A4C93, 0xFF924C, 0x52B788, 0xF15BB5, 0x00BBF9, 0x9B5DE5 }, // 2: Sunset Pop
        };

        private const string DefaultModel = "deeplabv3_plus_v2_LaPa.onnx";
        private static readonly string[] ImgExt = { ".jpg", ".jpeg", ".png", ".bmp", ".webp" };

        // ---------- State ----------
        private InferenceSession session;
        private readonly object sess = new object();
        private readonly byte[] lut = new byte[256 * 3]; // BGR per class id
        private int styleIdx = 0;
        private double alpha = 0.5, maskThresh = 0.0;
        private bool ready, started;
        private int mode = 0;            // 0 Image, 1 Webcam, 2 Video, 3 Folder
        private int normMode = 2;        // 0 ImageNet, 1 all-0.5, 2 none
        private bool div255, rgbOrder;   // preprocessing options

        private Mat srcImage;                 // image mode source
        private string[] folderImages;        // all images in folder
        private string[] tilePaths;           // the 4 images currently shown
        private readonly Random rnd = new Random();

        private Mat lastResult;               // latest result (image / grid / stream frame)
        private readonly object frameLock = new object();
        private WriteableBitmap wb;
        private readonly DispatcherTimer debounce;
        private int staticVer;                // discards stale static-inference results

        // streaming (webcam / video)
        private CancellationTokenSource cts;
        private Task streamTask;
        private volatile bool paused, uiBusy;
        private bool streaming;
        private readonly List<int> cams = new List<int>();
        private int camPos;
        private string videoPath;

        public MainWindow()
        {
            InitializeComponent(); // WindowState="Maximized" is set in XAML (opens maximized)
            BuildLut();
            debounce = new DispatcherTimer { Interval = TimeSpan.FromMilliseconds(250) };
            debounce.Tick += (s, e) => { debounce.Stop(); Refresh(); };
            ready = true;
        }

        private void Window_Loaded(object sender, RoutedEventArgs e)
        {
            if (started) return;
            started = true;
            string path = Path.Combine(AppContext.BaseDirectory, DefaultModel);
            if (File.Exists(path)) _ = LoadModelAsync(path);
            else SetStatus("👋 Welcome! Load a model (ONNX) to begin.");
        }

        private void Window_Closing(object sender, System.ComponentModel.CancelEventArgs e) { cts?.Cancel(); }

        // ======================= Helpers =======================
        private void SetStatus(string s) => StatusText.Text = s;

        private void BuildLut()
        {
            var pal = Palettes[styleIdx];
            for (int i = 0; i < 256; i++)
            {
                byte b, g, r;
                if (i < pal.Length) { uint c = pal[i]; b = (byte)(c & 255); g = (byte)((c >> 8) & 255); r = (byte)((c >> 16) & 255); }
                else { var rr = new Random(1000 + i * 7 + styleIdx); b = (byte)rr.Next(60, 256); g = (byte)rr.Next(60, 256); r = (byte)rr.Next(60, 256); }
                lut[i * 3] = b; lut[i * 3 + 1] = g; lut[i * 3 + 2] = r;
            }
        }

        private string PickFile(string title, string filter)
        {
            var d = new OpenFileDialog { Title = title, Filter = filter };
            return d.ShowDialog(this) == true ? d.FileName : null;
        }

        private string PickFolder()
        {
            var d = new OpenFolderDialog { Title = "Select a folder with images" };
            return d.ShowDialog(this) == true ? d.FolderName : null;
        }

        private void SaveResult(string prefix)
        {
            Mat copy;
            lock (frameLock) { copy = lastResult?.Clone(); }
            if (copy == null) { SetStatus("Nothing to save yet."); return; }
            try
            {
                var d = new SaveFileDialog
                {
                    Title = "Save result",
                    Filter = "PNG image|*.png|JPEG image|*.jpg",
                    FileName = prefix + "_" + DateTime.Now.ToString("yyyyMMdd_HHmmss")
                };
                if (d.ShowDialog(this) == true)
                {
                    string ext = Path.GetExtension(d.FileName).ToLower();
                    if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") ext = ".png";
                    Cv2.ImEncode(ext, copy, out byte[] buf);
                    File.WriteAllBytes(d.FileName, buf);
                    SetStatus("💾 Saved: " + d.FileName);
                }
            }
            catch (Exception ex) { SetStatus("⚠ Save failed: " + ex.Message); }
            finally { copy.Dispose(); }
        }

        private static (byte[] d, int w, int h) ToBgr24(Mat m)
        {
            Mat c = m.IsContinuous() ? m : m.Clone();
            try
            {
                var d = new byte[c.Width * c.Height * 3];
                Marshal.Copy(c.Data, d, 0, d.Length);
                return (d, c.Width, c.Height);
            }
            finally { if (!ReferenceEquals(c, m)) c.Dispose(); }
        }

        private void ShowFrame(byte[] d, int w, int h, double fps = -1)
        {
            if (wb == null || wb.PixelWidth != w || wb.PixelHeight != h)
            {
                wb = new WriteableBitmap(w, h, 96, 96, PixelFormats.Bgr24, null);
                View.Source = wb;
            }
            wb.WritePixels(new Int32Rect(0, 0, w, h), d, w * 3, 0);
            Hint.Visibility = Visibility.Collapsed;
            InfoText.Text = $"{w}×{h}";
            if (fps > 0) { FpsText.Text = $"⚡ FPS {fps:F1}"; FpsBadge.Visibility = Visibility.Visible; }
        }

        private void ClearView()
        {
            staticVer++; // any inference still running is now stale
            View.Source = null; wb = null;
            Hint.Visibility = Visibility.Visible;
            FpsBadge.Visibility = Visibility.Collapsed;
            InfoText.Text = "";
            lock (frameLock) { lastResult?.Dispose(); lastResult = null; }
        }

        // ======================= Model =======================
        private async void LoadModel_Click(object s, RoutedEventArgs e)
        {
            string path = PickFile("Load ONNX model", "ONNX model|*.onnx|All files|*.*");
            if (path != null) await LoadModelAsync(path);
        }

        private async Task LoadModelAsync(string path)
        {
            SetStatus("⏳ Loading model…");
            try
            {
                var (prov, info) = await Task.Run(() =>
                {
                    InferenceSession ns; string pv;
                    try
                    {
                        var so = new SessionOptions();
                        so.AppendExecutionProvider_CUDA();
                        ns = new InferenceSession(path, so); pv = "GPU (CUDA)";
                    }
                    catch { ns = new InferenceSession(path); pv = "CPU (CUDA unavailable)"; }
                    InferenceSession old;
                    lock (sess) { old = session; session = ns; }
                    old?.Dispose();
                    var im = ns.InputMetadata.First().Value; var om = ns.OutputMetadata.First().Value;
                    return (pv, $"input {string.Join("×", im.Dimensions)}  →  output {string.Join("×", om.Dimensions)}");
                });
                ModelText.Text = Path.GetFileName(path);
                ProviderText.Text = "⚡ " + prov;
                ModelInfo.Text = info;
                SetStatus("✅ Model ready: " + Path.GetFileName(path));
                Refresh();
            }
            catch (Exception ex) { SetStatus("⚠ Model error: " + ex.Message); }
        }

        // ======================= Inference =======================
        // Input: BGR float 0..255 (same as the original app), NHWC or NCHW auto-detected.
        // Output: [1,H,W,C] / [1,C,H,W] scores or [1,H,W] label map, auto-detected.
        private Mat Segment(Mat src)
        {
            float[] output; int[] od;
            lock (sess)
            {
                if (session == null) throw new InvalidOperationException("Load a model first.");
                string name = session.InputMetadata.Keys.First();
                var dims = session.InputMetadata[name].Dimensions;
                bool nchw = dims.Length == 4 && dims[1] == 3;
                int ih = nchw ? dims[2] : dims[1], iw = nchw ? dims[3] : dims[2];
                if (ih <= 0) ih = 512; if (iw <= 0) iw = 512;

                using var rs = new Mat(); Cv2.Resize(src, rs, new OpenCvSharp.Size(iw, ih));
                if (rgbOrder) Cv2.CvtColor(rs, rs, ColorConversionCodes.BGR2RGB);
                using var f = new Mat(); rs.ConvertTo(f, MatType.CV_32FC3, div255 ? 1.0 / 255.0 : 1.0);
                var data = new float[ih * iw * 3];
                Marshal.Copy(f.Data, data, 0, data.Length);
                if (normMode < 2)
                {
                    float[] mean = normMode == 0 ? new[] { 0.485f, 0.456f, 0.406f } : new[] { 0.5f, 0.5f, 0.5f };
                    float[] std = normMode == 0 ? new[] { 0.229f, 0.224f, 0.225f } : new[] { 0.5f, 0.5f, 0.5f };
                    if (!rgbOrder) { Array.Reverse(mean); Array.Reverse(std); } // match channel order of the data
                    for (int i = 0; i < data.Length; i += 3)
                        for (int c = 0; c < 3; c++) data[i + c] = (data[i + c] - mean[c]) / std[c];
                }
                if (nchw)
                {
                    int hw0 = ih * iw; var t = new float[data.Length];
                    for (int p = 0; p < hw0; p++) for (int c = 0; c < 3; c++) t[c * hw0 + p] = data[p * 3 + c];
                    data = t;
                }
                var tensor = new DenseTensor<float>(data, nchw ? new[] { 1, 3, ih, iw } : new[] { 1, ih, iw, 3 });
                using var res = session.Run(new[] { NamedOnnxValue.CreateFromTensor(name, tensor) });
                var ot = res.First().AsTensor<float>();
                od = ot.Dimensions.ToArray(); output = ot.ToArray();
            }

            int C, oh, ow; bool nhwc = false;
            if (od.Length == 4)
            {
                if (od[3] < od[1]) { nhwc = true; oh = od[1]; ow = od[2]; C = od[3]; }
                else { oh = od[2]; ow = od[3]; C = od[1]; }
            }
            else { oh = od[od.Length - 2]; ow = od[od.Length - 1]; C = 1; }

            int hw = oh * ow;
            var mask = new byte[hw]; var color = new byte[hw * 3];
            for (int p = 0; p < hw; p++)
            {
                int best = 0;
                if (od.Length == 4)
                {
                    float bv = output[nhwc ? p * C : p];
                    for (int c = 1; c < C; c++)
                    {
                        float v = output[nhwc ? p * C + c : c * hw + p];
                        if (v > bv) { bv = v; best = c; }
                    }
                    if (bv < maskThresh) best = 0;
                }
                else best = (int)output[p];
                if (best > 255) best = 255;
                mask[p] = (byte)best;
                if (best > 0) { color[p * 3] = lut[best * 3]; color[p * 3 + 1] = lut[best * 3 + 1]; color[p * 3 + 2] = lut[best * 3 + 2]; }
            }

            using var maskMat = Mat.FromPixelData(oh, ow, MatType.CV_8UC1, mask);
            using var colorMat = Mat.FromPixelData(oh, ow, MatType.CV_8UC3, color);
            using var maskUp = new Mat(); using var colorUp = new Mat();
            var osz = new OpenCvSharp.Size(src.Width, src.Height);
            Cv2.Resize(maskMat, maskUp, osz, 0, 0, InterpolationFlags.Nearest);
            Cv2.Resize(colorMat, colorUp, osz, 0, 0, InterpolationFlags.Nearest);

            using var blended = new Mat(); using var nz = new Mat();
            double a = alpha;
            Cv2.AddWeighted(src, 1 - a, colorUp, a, 0, blended);
            Cv2.Threshold(maskUp, nz, 0, 255, ThresholdTypes.Binary);
            var final = src.Clone();
            blended.CopyTo(final, nz);
            return final; // FPS is drawn as a WPF overlay badge, so saved/captured frames stay clean
        }

        private async Task RunStatic(Func<Mat> work, string what)
        {
            int ver = ++staticVer;
            var sw = Stopwatch.StartNew();
            SetStatus($"🧠 Running {what} inference…");
            try
            {
                var (r, d, w, h) = await Task.Run(() =>
                {
                    var m = work();
                    var (bd, bw, bh) = ToBgr24(m);
                    return (m, bd, bw, bh);
                });
                if (ver != staticVer) { r.Dispose(); return; } // a newer run or Clear happened meanwhile
                lock (frameLock) { lastResult?.Dispose(); lastResult = r; }
                ShowFrame(d, w, h);
                SetStatus($"✅ {what} done in {sw.ElapsedMilliseconds} ms");
            }
            catch (Exception ex) { if (ver == staticVer) SetStatus("⚠ " + ex.Message); }
        }

        // Re-run current static content (after model / slider / style changes)
        private void Refresh()
        {
            if (!ready || session == null) return;
            if (mode == 0 && srcImage != null)
            {
                var s = srcImage.Clone();
                _ = RunStatic(() => { using (s) return Segment(s); }, "Image");
            }
            else if (mode == 3 && tilePaths != null)
            {
                var p = tilePaths;
                _ = RunStatic(() => BuildGrid(p), "Folder");
            }
        }

        private void Alpha_Changed(object s, RoutedPropertyChangedEventArgs<double> e)
        {
            if (!ready) return;
            alpha = e.NewValue; AlphaVal.Text = alpha.ToString("0.00"); Kick();
        }

        private void Thresh_Changed(object s, RoutedPropertyChangedEventArgs<double> e)
        {
            if (!ready) return;
            maskThresh = e.NewValue; ThreshVal.Text = maskThresh <= 0 ? "off" : maskThresh.ToString("0.00"); Kick();
        }

        private void Pre_Changed(object s, RoutedEventArgs e)
        {
            if (!ready) return;
            normMode = NormCombo.SelectedIndex; div255 = DivSwitch.IsChecked == true; rgbOrder = OrderCombo.SelectedIndex == 1;
            Kick();
        }

        private void Combo_Changed(object s, SelectionChangedEventArgs e) => Pre_Changed(s, e);

        private void Kick() { if (ready) { debounce.Stop(); debounce.Start(); } }

        private void Style_Click(object s, RoutedEventArgs e)
        {
            styleIdx = int.Parse((string)((FrameworkElement)s).Tag);
            Style0.IsChecked = styleIdx == 0; Style1.IsChecked = styleIdx == 1; Style2.IsChecked = styleIdx == 2;
            BuildLut();
            SetStatus("🎭 Mask style changed");
            Refresh();
        }

        // ======================= Mode switching =======================
        private async void Mode_Checked(object s, RoutedEventArgs e)
        {
            if (!ready) return;
            mode = int.Parse((string)((FrameworkElement)s).Tag);
            PanelImage.Visibility = mode == 0 ? Visibility.Visible : Visibility.Collapsed;
            PanelWebcam.Visibility = mode == 1 ? Visibility.Visible : Visibility.Collapsed;
            PanelVideo.Visibility = mode == 2 ? Visibility.Visible : Visibility.Collapsed;
            PanelFolder.Visibility = mode == 3 ? Visibility.Visible : Visibility.Collapsed;
            await StopStream();
            ClearView();
            SetStatus("Mode: " + new[] { "Image", "Webcam", "Video", "Folder" }[mode]);
            Refresh();
        }

        // ======================= Image =======================
        private void Img_Load(object s, RoutedEventArgs e)
        {
            string path = PickFile("Load image", "Images|*.jpg;*.jpeg;*.png;*.bmp;*.webp|All files|*.*");
            if (path == null) return;
            var m = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
            if (m.Empty()) { m.Dispose(); SetStatus("⚠ Cannot read image"); return; }
            srcImage?.Dispose(); srcImage = m;
            if (session == null) { SetStatus("Load a model first."); return; }
            Refresh(); // inference runs immediately
        }

        private void Img_Clear(object s, RoutedEventArgs e) { srcImage?.Dispose(); srcImage = null; ClearView(); SetStatus("Cleared"); }
        private void Img_Save(object s, RoutedEventArgs e) => SaveResult("face_parsing");

        // ======================= Folder =======================
        private void Fld_Load(object s, RoutedEventArgs e)
        {
            string dir = PickFolder();
            if (dir == null) return;
            folderImages = Directory.GetFiles(dir).Where(f => ImgExt.Contains(Path.GetExtension(f).ToLower())).ToArray();
            if (folderImages.Length == 0) { SetStatus("No images in that folder."); return; }
            SetStatus($"📁 {folderImages.Length} images loaded");
            ShuffleTiles();
        }

        private void Fld_Shuffle(object s, RoutedEventArgs e) => ShuffleTiles();

        private void ShuffleTiles()
        {
            if (folderImages == null || folderImages.Length == 0) { SetStatus("Load a folder first."); return; }
            if (session == null) { SetStatus("Load a model first."); return; }
            tilePaths = folderImages.OrderBy(_ => rnd.Next()).Take(4).ToArray();
            Refresh();
        }

        private void Fld_Clear(object s, RoutedEventArgs e) { folderImages = null; tilePaths = null; ClearView(); SetStatus("Cleared"); }
        private void Fld_Save(object s, RoutedEventArgs e) => SaveResult("face_parsing_grid");

        // 2x2 grid of 4 segmented images (big cells keep it sharp)
        private Mat BuildGrid(string[] paths)
        {
            int cw = 800, ch = 600;
            var grid = new Mat(ch * 2, cw * 2, MatType.CV_8UC3, Scalar.All(0));
            for (int i = 0; i < paths.Length && i < 4; i++)
            {
                using var im = Cv2.ImDecode(File.ReadAllBytes(paths[i]), ImreadModes.Color);
                if (im.Empty()) continue;
                using var seg = Segment(im);
                double r = Math.Min((double)cw / seg.Width, (double)ch / seg.Height);
                int w = Math.Max(1, (int)(seg.Width * r)), h = Math.Max(1, (int)(seg.Height * r));
                using var rz = new Mat();
                Cv2.Resize(seg, rz, new OpenCvSharp.Size(w, h), 0, 0, InterpolationFlags.Area);
                int x = (i % 2) * cw + (cw - w) / 2, y = (i / 2) * ch + (ch - h) / 2;
                using var roi = new Mat(grid, new OpenCvSharp.Rect(x, y, w, h));
                rz.CopyTo(roi);
            }
            return grid;
        }

        // ======================= Streaming (webcam / video) =======================
        private async Task StopStream()
        {
            cts?.Cancel();
            if (streamTask != null) { try { await streamTask; } catch { } }
            cts = null; streamTask = null; streaming = false; paused = false;
            PlayPauseBtn.Content = "▶ Play";
            FpsBadge.Visibility = Visibility.Collapsed;
        }

        private void RunStream(VideoCapture cap, bool video, string label)
        {
            if (session == null) { cap.Dispose(); SetStatus("Load a model first."); return; }
            streaming = true; paused = false;
            PlayPauseBtn.Content = "⏸ Pause";
            cts = new CancellationTokenSource();
            var token = cts.Token;
            SetStatus("▶ Streaming: " + label);
            streamTask = Task.Run(() =>
            {
                bool natural = false;
                try
                {
                    using (cap)
                    using (var frame = new Mat())
                    {
                        double vfps = cap.Fps; if (vfps <= 1 || vfps > 240) vfps = 30;
                        double smooth = 0; var sw = new Stopwatch();
                        while (!token.IsCancellationRequested)
                        {
                            if (paused) { Thread.Sleep(30); continue; }
                            sw.Restart();
                            if (!cap.Read(frame) || frame.Empty())
                            {
                                if (video) { natural = true; break; }
                                continue;
                            }
                            using var final = Segment(frame);
                            var (d, w, h) = ToBgr24(final);
                            lock (frameLock) { lastResult?.Dispose(); lastResult = final.Clone(); }
                            if (!uiBusy)
                            {
                                uiBusy = true;
                                double fpsNow = smooth;
                                Dispatcher.BeginInvoke(new Action(() =>
                                {
                                    try { if (!token.IsCancellationRequested) ShowFrame(d, w, h, fpsNow); }
                                    finally { uiBusy = false; }
                                }));
                            }
                            if (video)
                            {
                                double wait = 1000.0 / vfps - sw.Elapsed.TotalMilliseconds;
                                if (wait > 1) Thread.Sleep((int)wait);
                            }
                            double inst = 1000.0 / Math.Max(1.0, sw.Elapsed.TotalMilliseconds);
                            smooth = smooth == 0 ? inst : 0.9 * smooth + 0.1 * inst;
                        }
                    }
                }
                catch (Exception ex) { Dispatcher.BeginInvoke(new Action(() => SetStatus("⚠ " + ex.Message))); }
                if (natural && !token.IsCancellationRequested)
                    Dispatcher.BeginInvoke(new Action(() =>
                    {
                        streaming = false; PlayPauseBtn.Content = "▶ Play";
                        FpsBadge.Visibility = Visibility.Collapsed;
                        SetStatus("🏁 Video finished");
                    }));
            });
        }

        // ----- Webcam -----
        private async Task Rescan()
        {
            await StopStream();
            SetStatus("🔎 Scanning cameras…");
            var found = await Task.Run(() =>
            {
                var l = new List<int>();
                for (int i = 0; i < 6; i++)
                {
                    using var vc = new VideoCapture(i, VideoCaptureAPIs.DSHOW);
                    if (vc.IsOpened()) l.Add(i);
                }
                return l;
            });
            cams.Clear(); cams.AddRange(found); camPos = 0;
            SetStatus(cams.Count == 0 ? "No webcam found." : $"📷 Found {cams.Count} camera(s): " + string.Join(", ", cams));
        }

        private async Task StartCam()
        {
            await StopStream();
            int idx = cams[camPos % cams.Count];
            SetStatus($"Opening camera {idx}…");
            var cap = await Task.Run(() =>
            {
                var c = new VideoCapture(idx, VideoCaptureAPIs.DSHOW);
                if (c.IsOpened()) { c.Set(VideoCaptureProperties.FrameWidth, 1280); c.Set(VideoCaptureProperties.FrameHeight, 720); }
                return c;
            });
            if (!cap.IsOpened()) { cap.Dispose(); SetStatus($"⚠ Cannot open camera {idx}"); return; }
            RunStream(cap, false, $"Camera {idx}");
        }

        private async void Cam_Start(object s, RoutedEventArgs e)
        {
            if (session == null) { SetStatus("Load a model first."); return; }
            if (cams.Count == 0) await Rescan();
            if (cams.Count == 0) return;
            await StartCam();
        }

        private async void Cam_Swap(object s, RoutedEventArgs e)
        {
            if (cams.Count == 0) await Rescan();
            if (cams.Count < 2) { SetStatus("Only one camera available."); return; }
            camPos = (camPos + 1) % cams.Count;
            if (streaming) await StartCam(); else SetStatus($"Next camera: {cams[camPos]} (press Start)");
        }

        private async void Cam_Stop(object s, RoutedEventArgs e) { await StopStream(); SetStatus("⏹ Webcam stopped"); }
        private async void Cam_Clear(object s, RoutedEventArgs e) { await StopStream(); ClearView(); SetStatus("Cleared"); }
        private async void Cam_Rescan(object s, RoutedEventArgs e) => await Rescan();

        private void Cam_Capture(object s, RoutedEventArgs e)
        {
            Mat copy; lock (frameLock) { copy = lastResult?.Clone(); }
            if (copy == null) { SetStatus("No frame to capture."); return; }
            string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyPictures), "Makers");
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "capture_" + DateTime.Now.ToString("yyyyMMdd_HHmmss") + ".png");
            Cv2.ImEncode(".png", copy, out byte[] buf);
            File.WriteAllBytes(path, buf);
            copy.Dispose();
            SetStatus("📸 Captured: " + path);
        }

        // ----- Video -----
        private async Task StartVideo()
        {
            await StopStream();
            var cap = await Task.Run(() => new VideoCapture(videoPath));
            if (!cap.IsOpened()) { cap.Dispose(); SetStatus("⚠ Cannot open video"); return; }
            RunStream(cap, true, Path.GetFileName(videoPath));
        }

        private async void Vid_Select(object s, RoutedEventArgs e)
        {
            string p = PickFile("Select video", "Videos|*.mp4;*.avi;*.mkv;*.mov;*.wmv;*.webm|All files|*.*");
            if (p == null) return;
            if (session == null) { SetStatus("Load a model first."); return; }
            videoPath = p;
            await StartVideo();
        }

        private async void Vid_PlayPause(object s, RoutedEventArgs e)
        {
            if (streaming)
            {
                paused = !paused;
                PlayPauseBtn.Content = paused ? "▶ Play" : "⏸ Pause";
                SetStatus(paused ? "⏸ Paused" : "▶ Playing");
                return;
            }
            if (videoPath == null) { SetStatus("Select a video first."); return; }
            await StartVideo();
        }

        private async void Vid_Stop(object s, RoutedEventArgs e) { await StopStream(); SetStatus("⏹ Video stopped"); }
        private async void Vid_Clear(object s, RoutedEventArgs e) { await StopStream(); videoPath = null; ClearView(); SetStatus("Cleared"); }
    }
}