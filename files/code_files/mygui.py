import time
st = time.time()
import numpy as np
import os
import dearpygui.dearpygui as dpg
from sam import Sam_predictor
import torch
import threading

from collections import defaultdict
from scipy.spatial.transform import Rotation as ScipyRotation
from concurrent.futures import ThreadPoolExecutor
import cv2
import json


from helper import  build_parser, sigmoid
from helper import  normalize_map, normalize_map_gs, BrushStrokeManager, TimingLogger, set_zoom_scale, multi_click_anchored_bbox_depth_weight

from async_sam import ASyncSAMProcessor

from render_adapter import TorchNGPRenderAdapter, GaussianSplattingRenderAdapter

from files.utils import Trainer, seed_everything, generate_centroid_views
from files.network import NeRFNetwork

print(f'Finished all imports by {time.time() - st}')
class NGPGUI:
    def __init__(self):
        """Initialize the NGP renderer with a trained snapshot
        
        Args:
            snapshot_path (str): Path to the .msgpack/.ingp snapshot file
        """
        print(f'Inside init by {time.time() - st}')
        
        parser = build_parser()
        opt = parser.parse_args()

        seed_everything(opt.seed)

        #print(opt)
        device= torch.device('cuda')
        if opt.backbone == 'nerf':
            nerf_model = NeRFNetwork(
                encoding="hashgrid",
                bound=opt.bound,
                cuda_ray=opt.cuda_ray,
                density_scale=1,
                min_near=opt.min_near,
                density_thresh=opt.density_thresh,
                bg_radius=opt.bg_radius,
                is_fp16=opt.fp16,
                opt=opt
            )

            
            if opt.data_type == 'llff':
                optimizer = torch.optim.Adam(nerf_model.get_params(opt.lr), eps=1e-15)
                # decay to 0.1 * init_lr at last iter step
                #scheduler = lambda optimizer: torch.optim.lr_scheduler.LambdaLR(optimizer, lambda iter: 0.1 ** min(iter / opt.iters, 1))
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda iter: 0.1 ** min(iter / opt.iters, 1))
            elif opt.data_type in ['mip', '3dfront']:
                optimizer = torch.optim.Adam(nerf_model.get_params(opt.lr), eps=1e-15)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda iter: 0.1 ** min(iter / opt.iters, 1))
            
            else:
                print(f"[ERROR] Invalid data_type of the dataset")
                return

            trainer = Trainer(name="ngp", opt=opt, model=nerf_model, device=device, workspace=opt.workspace, fp16=opt.fp16, optimizer=optimizer, lr_scheduler=scheduler)
            trainer.model.eval()

            #wrap the trainer
            self.testbed = TorchNGPRenderAdapter(trainer, opt)

            self.testbed.trainer.load_checkpoint()
        
        elif opt.backbone in ['2dgs']:
            from files.gsroot import addGsToPath
            addGsToPath()

            self.testbed = GaussianSplattingRenderAdapter(opt, device=device, defer_heavy_init=True)
            
        
        else:
            raise ValueError("backbone should be in [nerf, 2dgs]")
        
        scene_name = os.path.basename(opt.workspace.rstrip('/'))
        log_path = os.path.join(opt.workspace, f'_divas_timing_{scene_name}.log')
        self.timing = TimingLogger(scene_name=scene_name, log_path=log_path)
        self.testbed.timing = self.timing  # inject into adapter for render-time logging
        self.testbed.timing_record_render = False  # one-shot flag, set before centroid renders


        print(f'Finished creating GaussianSplatting object by {time.time() - st}')
        
        # ----─ Resolve absolute path for SAM checkpoint (before any threading) ----─ 
        _my_code_dir = os.path.dirname(os.path.abspath(__file__))
        _sam_ckpt = os.path.join(_my_code_dir, "../../sam_ckpt/sam_vit_h_4b8939.pth")
        _sam_ckpt = os.path.abspath(_sam_ckpt)
        _executor = ThreadPoolExecutor(max_workers=3)

        # 1. Fire SAM loading immediately (biggest bottleneck)
        def _timed_sam():
            _t0 = time.time()                                    
            p = Sam_predictor(torch.device('cuda:0'), _sam_ckpt)        
            per_job_times['sam_init'] = time.time() - _t0
            return p
        _sam_future = _executor.submit(_timed_sam)
        
        # Initialize camera parameters
        self.initial_yaw = self.testbed.yaw
        self.initial_pitch = self.testbed.pitch
        self.initial_distance = self.testbed.scale
        self.initial_center = self.testbed.look_at
        self.c2w = None
        self.center = self.testbed.look_at
        self.up_dir = self.testbed.up_dir
        self.np_coords = []
        self.yaw = self.testbed.yaw
        self.pitch = self.testbed.pitch
        self.distance = self.testbed.scale
        self.quat = None
        self.initial_quat = None

        self.testbed.c2w = self.c2w

        #Initialize controls
        self.json_object = {
            "toggle_state": False,
            "use_negative_prompts": False,
            "render": False,
            "stroke_color_proj": np.array([0.0,1.0,0.0,1.0]), # Green for projected points
            "stroke_color_pos": np.array([0.0, 0.0, 1.0, 1.0]), # Blue for positive prompts
            "stroke_color_neg": np.array([1.0, 0.0, 0.0, 1.0]),  # Red for negative prompts
            "height": self.testbed.H,
            "width": self.testbed.W,
            "channels":4,
            "show_masked":False,
            "scale": 1.0,
            "sleep_time": 0.25,
            "threshold": 0.5,
            "centroid_view": False,
            "is_iterative_mode": False,
            "fibonacci_sphere_view": False,
            "fibonacci_top5_toggle": False,
            "centroid_zoom": set_zoom_scale(opt.backbone, opt.data_type),  #Need to verify later
            "downscale": 1,
            "last_scroll_time": 0,
            "scroll_timeout": 0.3, #300 ms timeout
            "is_scrolling": False,
            "is_gs": opt.backbone == '2dgs'
        }
        self.npz_path = None

        
        if opt.data_type == 'llff':
            #LLFF Configs
            if not self.json_object["is_gs"]:
                self.testbed.hyperparams = {
                    'base_tolerance_multiplier':4.0,
                    'per_sample_bonus': 0.2,
                    'max_bonus':10,
                    'percent_covered_threshold':0.2,
                    'depth_range_factor':0.01,
                    'density_thresh':10,
                    'thin_structure_density_thresh': 50.0
                }
            else:
                self.testbed.hyperparams = {
                    'base_tolerance_multiplier':1.0,#scene-specific
                    'per_sample_bonus': 0.05,
                    'max_bonus':0.5,
                    'percent_covered_threshold':0.5,
                    'depth_range_factor':0.005,
                    'density_thresh':None,
                    'thin_structure_density_thresh': 0.5,
                    'SEE_THROUGH_GAP': 2.0,#scene-specific
                    'COVERAGE_THRESH': 0.5,#scene-specific
                    'cumulative_weight': 0.75
                }
        else:
            #Mip 360 Configs
            if not self.json_object["is_gs"]:
                self.testbed.hyperparams = {
                    'base_tolerance_multiplier':0.5,
                    'per_sample_bonus': 0.05,
                    'max_bonus':1,
                    'percent_covered_threshold':0.3,
                    'depth_range_factor':5,
                    'density_thresh':5,
                    'thin_structure_density_thresh': 30.0
                }
            else:
                self.testbed.hyperparams = {
                    'base_tolerance_multiplier':1.0,
                    'per_sample_bonus': 0.05,
                    'max_bonus':0.5,
                    'percent_covered_threshold':0.5, #scene-specific
                    'depth_range_factor':0.005,
                    'density_thresh':None,
                    'thin_structure_density_thresh': 0.5,
                    'SEE_THROUGH_GAP': 1.5, #scene-specific
                    'COVERAGE_THRESH': 0.5,#scene-specific
                    'cumulative_weight': 0.75
                }

        self.image_data = None
        self.tuple_val = None
        self.rgb_img = None
        self.mask_img = None
        self.logit_value = 2.0 # Strength for converting binary mask to logits (tuneable)
        self.segment_data_for_sam = {}
        self.render_mask_data = []
        self.normalized_depths_data = []
        self.click_depths = []
        self.centroid_bg_mask_data = []
        self.thresholds = []
        self.path = opt.workspace #str(Path(workspace_path))
        self.roi_centroids = None
        self.crop_views = []
        self.current_crop_idx = 0
        self.centroid_base_view_data = {}
        print(f'self.path {self.path}')

        self.brush_manager = BrushStrokeManager(brush_size=6)
        print(f"[Brush] Brushstroke feature initialized")
        self.click_count = 0
        self.segmentationComplete = False


        #--------NEW THREADING LOGIC-----
        self.render_buffer = None # A palce to store the result from the render thread
        self.lock = threading.Lock() #To safely access shared data
        self.renderReqId = 0       # ticket bumped whenever a centroid view's camera is set
        self.renderBufferId = -1   # ticket of the frame currently in render_buffer
        self.lastConsumedId = -1   # ticket of the last frame taken (main loop or waiter)
        self.render_thread = threading.Thread(target=self._threaded_render_loop, daemon=True)
        #self.render_thread = threading.Thread(target=self.render_frame, daemon=True)
        self.exit_event = threading.Event()
        self.need_update = True

        #------------Asynchronous implementation------------------
        self.anchor_views_params = [] # List to store params (yaw, pitch, etc.) or indices of selected anchors
        self.current_anchor_index = -1
        self.centroid_views_for_anchors = {} # Dict mapping anchor_key -> list of centroid view data (pose, key, etc.)
        self.current_centroid_index = -1

        self.collected_masks_all = {} # Accumulates ALL masks: {view_id: (masks, scores, logits)}
        self.masks_pending_for_3d_update = set() # view_ids ready for the next CUDA kernel run
        self.is_waiting_for_sam_or_3d = False # Flag to disable interaction during wait/update
        self.sam_preview_mask = None # (H, W) float32, sigmoid'd masks[1]; None = no preview
        self.sam_preview_active = False # whether the yellow overlay is currently displayed
        self._preview_img_cache = None
        self.anchor_view_keys_processed = set() # Track anchors whose centroids are done
        self.camera_params_data = [] #Track all the camera params of the masked views collected so far
        self.depth_maps_data = []  #Track all the depth maps of the masked views collected so far
        self.KEY_FLOAT_PRECISION = 3
        self.poses_full_precision = {}   # key -> 4x4 w2c used to render data_list[5] in the ablation baseline run
        
        if opt.enable_centroid:
            self.json_object["centroid_view"] = True
            self.roi_centroids = []
            self.testbed.centroid_view = True
        
        if opt.enable_fibonacci_sphere:
            self.json_object['fibonacci_sphere_view'] = True
            self.json_object['fibonacci_top5_toggle'] = True


        if self.json_object["is_gs"]:
            self.quat = tuple(self.testbed.gs_cam.rot.as_quat())
            self.initial_quat = self.quat

        t_setup_start = time.time()
        per_job_times = {}

        _heavy_futures = []
        def _timed(name, fn):                                                                                                            
            def _wrap(*a, **kw):                                                                                                         
                _t0 = time.time()                                                                                       
                r = fn(*a, **kw)                                                                                                         
                per_job_times[name] = time.time() - _t0         
                return r               
            return _wrap

        if opt.backbone == '2dgs':
            _heavy_futures.append(_executor.submit(_timed('voxel_grid', self.testbed.build_divas_gs_voxel_grid)))

            if opt.enable_fibonacci_sphere:
                _heavy_futures.append(_executor.submit(_timed('fibonacci_anchors', self.testbed.setup_fibonacci_anchor_views_gs)))
        
        elif opt.backbone == 'nerf':
            # NeRF fibonacci runs on CPU, fire it in background
            if opt.enable_fibonacci_sphere and hasattr(self.testbed, 'setup_fibonacci_anchor_views'):
                # For NeRF, the mip_dataset was loaded inside __init__ already;                                                          
                # fibonacci was computed synchronously. If you want to parallelize                                                       
                # it too, defer it similarly.                          
                pass
        
        #Wait for heavy tasks
        for f in _heavy_futures:
            f.result() # propagates exceptions
        
        if opt.backbone == '2dgs' and opt.enable_fibonacci_sphere and hasattr(self.testbed, 'fibonacci_w2c_poses'):                                                                             
            self.fibonacci_view_counter = self.testbed.fibonacci_view_counter                            
            self.fibonacci_total_views = self.testbed.fibonacci_total_views                                                              
            self.fibonacci_top_k_views = self.testbed.fibonacci_top_k_views
            self.need_update = True
            self.testbed.hyperparams['density_thresh'] = self.testbed.TRANSMITTANCE_FLOOR
            print(f"Density threshold: {self.testbed.hyperparams['density_thresh']}")
        
        elif opt.backbone == '2dgs':
            self.testbed.hyperparams['density_thresh'] = self.testbed.TRANSMITTANCE_FLOOR
            print(f"Density threshold: {self.testbed.hyperparams['density_thresh']}")

        #Load SAM
        self.collected_masks = {} # Store results {view_id: (masks, scores, logits)}

        self.sam_pred = _sam_future.result()      
        self.sam_processor = ASyncSAMProcessor(self.sam_pred)
        self.sam_processor.start_background_processing()

        _t_setup_wall = time.time() - t_setup_start
        _t_serial_sum = sum(per_job_times.values())
        for _name, _dt in per_job_times.items():                       
            self.timing.record(f'setup_{_name}', _dt * 1000.0)   # individual job
        self.timing.record('setup_wall_parallel', _t_setup_wall * 1000.0)
        self.timing.record('setup_wall_serial_eq', _t_serial_sum * 1000.0)  # what it would have been sequential
                
        # Mouse state tracking
        self.mouse_loc = np.array([0, 0])

        print(f'Going to Launch UI by {time.time() - st}')
        # Create window and UI
        self.init_ui()
        
    def init_ui(self):
        """Initialize the DearPyGui user interface"""
        dpg.create_context()
        # Reserve horizontal room for the side panel so it never overlaps the image.
        panelWidth = 500
        imgWidth   = self.json_object["width"]
        imgHeight  = self.json_object["height"]
        dpg.create_viewport(title="DivAS Segmentation", width=imgWidth + panelWidth, height=imgHeight)

        with dpg.texture_registry(show=False):
                default_value = np.zeros((self.json_object["height"], self.json_object["width"], self.json_object["channels"]),
                                          dtype=np.float32).flatten()
                print('reached here1')
                self.texture_id = dpg.add_raw_texture(
                    width=self.json_object["width"], 
                    height=self.json_object["height"], 
                    default_value=default_value,
                    format=dpg.mvFormat_Float_rgba,
                    tag="image"
                )
                #print(f"[DEBUG] texture_id dimensions {self.json_object['width']} {self.json_object['height']}")
        
        #Handlers
        with dpg.handler_registry():
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Left, callback=self.handle_mouse_drag)
            dpg.add_mouse_drag_handler(button=dpg.mvMouseButton_Right, callback=self.handle_mouse_pan)
            dpg.add_mouse_wheel_handler(callback=self.handle_mouse_scroll)
            dpg.add_mouse_move_handler(callback=self.handle_mouse_loc)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Left, callback=self.handle_mouse_release)
            dpg.add_mouse_release_handler(button=dpg.mvMouseButton_Right, callback=self.handle_pan_release)
            dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Left, callback=self.point_select_handler)
            dpg.add_mouse_click_handler(button=dpg.mvMouseButton_Right, callback=self.point_deselect_handler)

            #Key Handlers
            dpg.add_key_press_handler(key=dpg.mvKey_Spacebar, callback=self.toggle_sam_preview)
            dpg.add_key_press_handler(key=dpg.mvKey_Return, callback=self.finalize_and_suggest_next)

        # Render viewport
        with dpg.window(label="NGP Viewer",tag="NGP Viewer", width=imgWidth, height=imgHeight):
            dpg.add_image(self.texture_id, tag="image_widget")
        
        dpg.set_primary_window("NGP Viewer", True)

        # Controls
        with dpg.window(label="control", tag="control", pos=[imgWidth + 10, 0], 
                        width=panelWidth - 20, height=imgHeight, no_close=True, no_resize=False, no_move=True):
            
                
            dpg.add_slider_float(label="Yaw", tag="Yaw", default_value=self.yaw, 
                                min_value=-180.0, max_value=180.0, clamped=True,
                                callback=self.update_camera, show=not self.json_object["is_gs"])
            
            dpg.add_slider_float(label="Pitch", tag="Pitch", default_value=self.pitch,
                                min_value=-89.0, max_value=89.0, clamped=True,
                                callback=self.update_camera, show=not self.json_object["is_gs"])
            dpg.add_slider_float(label="Distance",tag="Distance", default_value=self.distance,
                                min_value=-10.0, max_value=10.0, clamped=True,
                                callback=self.update_camera)
            
            dpg.add_slider_float(label="percent_covered_threshold",                                                                      
                default_value=self.testbed.hyperparams.get('percent_covered_threshold', 0.2),                                            
                min_value=0.05, max_value=1.0, clamped= True,format="%.2f", show=self.json_object["is_gs"],                                                                       
                tag="hp_pct_covered")
                                    
            dpg.add_slider_float(label="see_through_gap",                                                                                
                default_value=self.testbed.hyperparams.get('SEE_THROUGH_GAP', 0.5),                                                      
                min_value=0.1, max_value=5, format="%.2f",  clamped= True, show=self.json_object["is_gs"],
                tag="hp_see_through")    

            dpg.add_slider_float(label="surfel_coverage",                                                                                
                default_value=self.testbed.hyperparams.get('COVERAGE_THRESH', 0.5),                                                      
                min_value=0.1, max_value=1.0, format="%.2f",  clamped= True, show=self.json_object["is_gs"],
                tag="hp_cover_thresh")                                                                                                   
                                                                                                                                        
            dpg.add_slider_float(label="base_tolerance_multiplier",                                                                      
                default_value=self.testbed.hyperparams.get('base_tolerance_multiplier', 1.0),
                min_value=0.1, max_value=4.0, format="%.2f", clamped= True, show=self.json_object["is_gs"],
                tag="hp_base_tol")
            
            if self.json_object["centroid_view"]:
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Stop Centroid Selection", tag="start_centroid_selection", callback=self.toggle_centroid_mode)
                    dpg.add_button(label="Generate Views from Centroids", tag="generate_from_centroids", enabled= False,
                                   callback=self.generate_views_from_centroids)

            with dpg.group(horizontal=True):
                dpg.add_button(label="add points",tag="get points",callback=self.select_points)
                dpg.add_button(label="remove points",tag="remove points",callback=self.clear_points, enabled=False)
                dpg.disable_item("remove points")

            # --- Iterative Refinement Controls --------
            with dpg.group(horizontal=True):
                dpg.add_button(label="Finalize & Next View [Enter]", tag="finalize_and_next_button",
                               callback=self.finalize_and_suggest_next)
            
            if self.json_object['fibonacci_sphere_view']:
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Fibonacci next view", tag="fibonacci_next_view", callback=self.fibonacci_next_view)
                    dpg.add_button(label="Fibonacci prev view", tag="fibonacci_prev_view", callback=self.fibonacci_prev_view)
                
                dpg.add_checkbox(label="Top-5 Fibonacci views", tag="toggle_fibonacci", default_value=True, callback=self.toggle_fibonacci_views)
            
            dpg.configure_item("finalize_and_next_button", show=False)
            
            with dpg.child_window(width=250*self.json_object["scale"], height=100*self.json_object["scale"], 
                                  horizontal_scrollbar=True,label="Views_Window",tag="Views_Window"):
                dpg.add_text("", tag="views",label="Views")
            
            dpg.add_checkbox(label="Use Negative Prompts", tag="use_negative_prompts", default_value=False, callback=self.toggle_negative_prompts)
            if self.json_object["is_gs"]:
                with dpg.group(horizontal=True):
                    dpg.add_button(label="Render Segment", tag="render_segment", callback=self.renderSegmentationSlider)
            
            dpg.add_button(label="Save Segmentation Data", tag="save_segmentation", callback=self.save_segmentation_data)

        with dpg.theme() as themeNoPadding:
            with dpg.theme_component(dpg.mvAll):                        
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 0, 0, category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 0, 0, category=dpg.mvThemeCat_Core)
                dpg.add_theme_style(dpg.mvStyleVar_CellPadding, 0, 0, category=dpg.mvThemeCat_Core)
        dpg.bind_item_theme("NGP Viewer", themeNoPadding)

        dpg.setup_dearpygui()
        dpg.show_viewport()
        
    
    def handle_mouse_release(self, sender, app_data):
        """
        Handles the release of the left mouse button.
        This is where brushstrokes are finalized
        """
        if not dpg.is_item_hovered("NGP Viewer"):
           #Reset brush manager if click is outside window
           self.brush_manager.reset()
           return

        # --- Point Selection Mode ---
        if self.json_object["toggle_state"]:
            #Finalize the stroke. The manager handles if it was a click or drag
            is_single_click, points_list = self.brush_manager.end_stroke()

            if not points_list:
                return #no points were generated
            
            #Add all generated points(could be 1 for a click, or many for a stroke)
            for (px, py) in points_list:
                #Call the helper function to add the point to data and color the image
                self._add_point_at_coord(int(px), int(py))
            
            #After processing, reset the brush manager
            self.brush_manager.reset()

        # --- Camera Mode --
        else:

            with self.lock:
                self.json_object["downscale"] = 1
                self.need_update = True
            #print(f"downscale reset to {self.json_object['downscale']} update queued")
        
    def handle_pan_release(self, sender, app_data):
        """Handles the release of the right mouse button"""

        if not self.json_object["toggle_state"]:
            with self.lock:
                self.json_object["downscale"] = 1
                self.need_update = True
    
    def handle_mouse_drag(self, sender, app_data):
        """Handles left-click drag to adjust yaw & pitch"""
        #mouse_pos = dpg.get_mouse_pos()
        #print(f'came insdie handle_mouse_drag ')
        if not dpg.is_item_hovered("NGP Viewer"):
            return
        
        if self.is_waiting_for_sam_or_3d:
            print("[INFO] Please wait for processing to complete.")
            return

        if self.json_object["toggle_state"]:
            return

        # =========================================================================
        # MODE 2: CAMERA ROTATION MODE (Toggle State = False)
        # =========================================================================
        #print(f'self.yaw {self.yaw} self.pitch {self.pitch} before delta')
        
        self.json_object["downscale"] = 0.25
        dx, dy = app_data[1], app_data[2]

        with self.lock: #Safely update camera params
            if self.json_object["is_gs"]:
                self.testbed.gs_cam.orbit(dx, dy)
                self.quat = tuple(self.testbed.gs_cam.rot.as_quat())
                # ADD: Re-lock center to centroid during iterative mode
                if self.json_object.get("is_iterative_mode", False):
                    anchor_key = self.anchor_views_params[self.current_anchor_index]
                    centroid_data = self.centroid_views_for_anchors[anchor_key][self.current_centroid_index]
                    locked_center = centroid_data['pos3d']
                    self.testbed.gs_cam.center = locked_center.copy()
                    self.center = locked_center.copy()
                    self.testbed.look_at = locked_center.copy()
                 
            else:            
                self.yaw += dx * 0.02   # Adjust yaw
                self.yaw = np.clip(self.yaw, -180, 180)
                self.pitch += dy * 0.02  # Adjust pitch (inverted)
                self.pitch = np.clip(self.pitch, -89, 89)  # Limit pitch range
                

                # Update UI sliders
                dpg.set_value("Yaw", self.yaw)
                dpg.set_value("Pitch", self.pitch)
            
            dpg.focus_item("control")  # "control" is the tag for the control window

            # Apply camera updates
            self.update_camera(None, None)
            
    
    def handle_mouse_pan(self, sender, app_data):
        """Handles right-click drag to adjust center(Look-at) point"""
        
        if not dpg.is_item_hovered("NGP Viewer") or self.json_object["toggle_state"]:
            print(f'returning from handle_mouse_drag')
            return
        
        # Centroid-Locked Orbit: prevent panning so the target stays centered for SAM                                                    
        if self.json_object.get("is_gs", False) and self.json_object.get("is_iterative_mode", False):                                                                             
            return

        self.json_object["downscale"] = 0.25
        dx, dy = app_data[1], app_data[2]

        with self.lock:
            if self.json_object["is_gs"]:
                self.testbed.gs_cam.pan(dx, dy)
                self.center = self.testbed.gs_cam.center
            else:
                self.center = self.testbed.mouse_pan(dx, dy)
                self.center = self.testbed.look_at
            
                # Update UI sliders
                dpg.set_value("Yaw", self.yaw)
                dpg.set_value("Pitch", self.pitch)
            
            self.update_camera(None, None)
            dpg.focus_item("control")  # "control" is the tag for the control window

    # Mouse wheel for zooming
    def handle_mouse_scroll(self, sender, app_data):
        """Handles mouse wheel zoom"""
        #mouse_pos = dpg.get_mouse_pos()
        dpg.focus_item("control")  # "control" is the tag for the control window
        if not dpg.is_item_hovered("NGP Viewer") or self.json_object["toggle_state"]:
            return

        
        self.json_object["downscale"] = 0.25
        self.json_object["is_scrolling"] = True
        self.json_object["last_scroll_time"] = time.time()
        wheel_delta = app_data
        
        with self.lock:
            if wheel_delta != 0:
                if self.json_object["is_gs"]:
                    self.testbed.gs_cam.zoom(wheel_delta)
                    self.distance = self.testbed.gs_cam.radius
                else:
                    self.distance *= 1.0 - wheel_delta * 0.03  # Adjust distance (zoom effect)
                    self.distance = np.clip(self.distance, 0.01, 10)  # Limit zoom range
                

                # Update UI slider
                dpg.set_value("Distance", self.distance)
                dpg.focus_item("control")  # "control" is the tag for the control window

            # Apply camera updates
            self.update_camera(None, None)
    
    def handle_mouse_loc(self, sender, app_data):
        # just the pixel coordinate in image
        if not self.json_object["toggle_state"]:
            return
        self.mouse_loc = np.array(app_data)
    
    def _generate_key(self):
        current_distance = round(self.distance, self.KEY_FLOAT_PRECISION) # Use self.distance here
        current_center_tuple = tuple(round(c, self.KEY_FLOAT_PRECISION) for c in self.center)
        
        if self.json_object["is_gs"]:
            #2DGS uses quaternions forrotation instead of Euler angles
            quat = self.testbed.gs_cam.rot.as_quat() # returns [x, y, z, w]
            quat_tuple = tuple(round(float(q), self.KEY_FLOAT_PRECISION) for q in quat)

            #format: (quaternion_tuple, distance, center_tuple)
            return tuple([quat_tuple, current_distance, current_center_tuple])
        else:
            current_yaw = round(self.yaw, self.KEY_FLOAT_PRECISION)
            current_pitch = round(self.pitch, self.KEY_FLOAT_PRECISION)
       
            return tuple([current_yaw, current_pitch, current_distance, current_center_tuple])

    def _add_point_at_coord(self, x, y):
        """
        Helper function to add a selection point at (x, y).
        This contains the logic extracted from the original point_select_handler.
        """

        img_data = self.tuple_val[4]

        if x > self.json_object["width"] or x < 0 or y > self.json_object["height"] or y < 0:
            return
        
        key_tuple = None # Initialize key_tuple
        is_gs = self.json_object["is_gs"]

        if self.json_object["centroid_view"]:

            key_tuple = self._generate_key()

            if is_gs:
                c2w_mat = np.copy(self.testbed.gs_cam.pose)
            else:
                c2w_mat = np.copy(self.testbed.c2w if self.c2w is not None else self.testbed.orbit_to_c2w(self.yaw, self.pitch, self.distance, self.center))
            
            # Store the 2D point and the context (view matrix and depth map)
            centroid_data = {
                'pos2d': (x, y),
                'c2w': c2w_mat,
                'key_tuple': key_tuple
            }
            
            print(f'centroid_data in add_point_at_coord {c2w_mat}')
            if is_gs:
                centroid_data['quat'] = key_tuple[0]
                centroid_data['depth_map']= np.copy(self.tuple_val[2][...,6]) # self.tuple_val[2][...,6] is median depth in the raw_depth_map
            else:
                centroid_data['yaw'] = key_tuple[0]
                centroid_data['pitch'] = key_tuple[1]
                centroid_data['depth_map']= np.copy(self.tuple_val[2]) # self.tuple_val[2] is the raw_depth_map
            
            self.roi_centroids.append(centroid_data)
            
            if is_gs:
                rot = ScipyRotation.from_quat(list(centroid_data['quat']))
                t_s1 = time.time()
                target_indices, r_initial, anchor_bbox, R_physical = \
                    self.testbed.compute_centroid_neighborhood(
                        pos2d=(x, y),
                        depth_map=centroid_data['depth_map'],
                        pose_matrix=c2w_mat,
                        rot=rot,
                    )
                centroid_data['r_initial'] = r_initial
                centroid_data['target_indices'] = target_indices
                centroid_data['anchor_bbox'] = anchor_bbox
                print(f"[Strategy1] r_initial={r_initial:.3f}, bbox={anchor_bbox}, R_physical={R_physical:.3f} "
                      f"time={1000*(time.time() - t_s1):.1f}ms")

                #Draw bbox on anchor image as visual feedback
                if anchor_bbox is not None:
                    x0, y0, x1, y1 = anchor_bbox
                    bbox_color = np.array([1.0, 0.5, 0.0, 1.0])  # orange
                    # Draw top/bottom rows and left/right columns
                    for bx in range(x0, x1 + 1):
                        if 0 <= bx < self.json_object["width"]:
                            if 0 <= y0 < self.json_object["height"]:
                                img_data[y0, bx] = bbox_color
                            if 0 <= y1 < self.json_object["height"]:
                                img_data[y1, bx] = bbox_color
                    
                    for by in range(y0, y1 + 1):
                        if 0 <= by < self.json_object["height"]:
                            if 0<= x0 < self.json_object["width"]:
                                img_data[by, x0] = bbox_color
                            if 0 <= x1 < self.json_object["width"]:
                                img_data[by, x1] = bbox_color


            if key_tuple not in self.centroid_base_view_data:
                pts = set()
                rgb = img_data[:, :, :3]
                alpha = img_data[:, :, -1][:, :, None]
                background_color = np.ones_like(rgb)
                rgb_blended = rgb * alpha + background_color * (1 - alpha)

                self.centroid_base_view_data[key_tuple] = [rgb_blended, pts, self.image_data, self.tuple_val[0], self.tuple_val[1], self.tuple_val[2]]
            
            self.centroid_base_view_data[key_tuple][1].add((x, y))



            # Use positive color for all points in centroid mode
            stroke_color = self.json_object["stroke_color_pos"]  # Blue
            print(f"[CENTROID] Added centroid point at ({x}, {y})")

        else:
            key_tuple = self._generate_key()
            print(f'key_tuple {key_tuple}')

            if key_tuple not in self.segment_data_for_sam:
                #print(f'img_data range min {img_data.min()} max {img_data.max()}')
                labeled_pts = {'pos': set(), 'neg': set(), 'proj': set(), 'proj_neg': set()}
                #Generate and store blended image
                rgb = img_data[:,:,:3]
                alpha = img_data[:,:,-1][:,:,None]
                #Blend with white background
                background_color = np.ones_like(rgb)  # White background
                rgb_blended = rgb * alpha + background_color * (1 - alpha)
                transpose_img = rgb_blended
                #print(f"transpose_img.shape {transpose_img.shape} min {transpose_img.min()} max {transpose_img.max()} {transpose_img.dtype}")

                self.segment_data_for_sam[key_tuple] = [transpose_img, labeled_pts, self.image_data, self.tuple_val[0], self.tuple_val[1], self.tuple_val[2]] #[rgb_blended_image, points selected, image with pts curated, norm_depth_map, norm_density_map, raw_depth_map]
                
                # Iterative path: remember which key holds the in-flight, uncommitted prompts.
                # 'select image' (toggle_state True->False) will discard this entry.
                if self.json_object.get("is_iterative_mode", False):
                    self.activeCentroidKey = key_tuple
                
                prev_val = dpg.get_value("views")
                if self.json_object["is_gs"]:
                    quat_str = tuple(round(float(q), 2) for q in self.quat)
                    new_val = prev_val + f"\nquat:{quat_str} dist:{round(self.distance, 2)}"
                else:
                    new_val = prev_val + f"\nyaw: {str(round(self.yaw,2))} pitch:{str(round(self.pitch,2))} distance:{round(self.distance,2)}"
                dpg.set_value("views", new_val)

            # Get the labeled_pts structure
            labeled_pts = self.segment_data_for_sam[key_tuple][1]
            # Determine if this is a positive or negative point based on checkbox
            use_negative = self.json_object["use_negative_prompts"]

            if use_negative:
                # Add to negative prompts
                labeled_pts['neg'].add((x, y))
                stroke_color = self.json_object["stroke_color_neg"]
                #print(f"[INFO] Added negative prompt at ({x}, {y})")
            else:
                #Add to positive prompts
                labeled_pts['pos'].add((x,y))
                stroke_color = self.json_object["stroke_color_pos"]
                #print(f"[INFO] Added positive prompt at ({x}, {y})")

        
        #print(f'come here x, y {x},{y} depth_map {self.tuple_val[2][y,x]}')

        #Use brush manager's brush size
        if self.testbed.is_segment:
            img_data = self.tuple_val[6]

        brush_radius = self.brush_manager.brush_size // 2
        for j in range(-brush_radius, brush_radius + 1):
            for i in range(-brush_radius, brush_radius + 1):
                px, py = x+i, y+j
                if px >= self.json_object["width"] or px < 0 or py >= self.json_object["height"] or py < 0:
                    continue
                else:
                    img_data[py,px] = stroke_color
        
        # ----- SAM preview: new prompt makes prior preview stale; clear it -------
        if self.sam_preview_active:
            self.sam_preview_active = False
            self.sam_preview_mask = None

        dpg.set_value("image", img_data.reshape(-1))
        if not self.json_object["centroid_view"]:
            self.segment_data_for_sam[key_tuple][2] = img_data # Save points curated image


    def point_select_handler(self, sender, app_data):
        """
        Handles the initial left-click (mouse down)
        This now only starts the brushstroke manager
        """

        if self.segmentationComplete:                                                              
            print("[INFO] Segmentation is finished. Restart the GUI to start a new one.")          
            return

        #mouse_pos = dpg.get_mouse_pos()
        dpg.focus_item("control")  # "control" is the tag for the control window
        if not dpg.is_item_hovered("NGP Viewer") or not self.json_object["toggle_state"]:
            return
        
        if self.is_waiting_for_sam_or_3d:
            print("[INFO] Please wait for processing to complete.")
            return

        if dpg.is_item_hovered("NGP Viewer") and self.json_object["toggle_state"]:
            image_widget_pos = dpg.get_item_pos("image_widget")
            #print(f'x y {x} {y}')
            
            x, y = int(self.mouse_loc[0] - image_widget_pos[0]), int(self.mouse_loc[1] - image_widget_pos[1]) #int(x-10), int(y-10) #So, that when pixel is colored there is no out of bounds issue
            print(f'point_select_handler (start stroke) x1 y1 {x} {y}')
            self.click_count += 1

            #Start tracking a new stroke
            #The BrushStrokeManager wil handle if this is a click or a drag
            self.brush_manager.start_stroke(x, y)

    
    def point_deselect_handler(self, sender, app_data):
        """
        Right-click deletion handler for both centroid and segmentation modes.
        """

        #mouse_pos = dpg.get_mouse_pos()
        dpg.focus_item("control")  # "control" is the tag for the control window
        if not dpg.is_item_hovered("NGP Viewer") or not self.json_object["toggle_state"]:
            return

        if dpg.is_item_hovered("NGP Viewer") and self.json_object["toggle_state"]:
            image_widget_pos = dpg.get_item_pos("image_widget")
            #print(f'x y {x} {y}')
            
            x, y = int(self.mouse_loc[0] - image_widget_pos[0]), int(self.mouse_loc[1] - image_widget_pos[1]) #int(x-10), int(y-10) #So, that when pixel is colored there is no out of bounds issue
            #print(f'x1 y1 {x} {y}')
            
            if x > self.json_object["width"] or x < 0 or y > self.json_object["height"] or y < 0:
                return
            
            if self.json_object["centroid_view"]:
                if not self.roi_centroids or len(self.roi_centroids) < 1:
                    print("no centroid markers to remove")
                    return
                #Extract the 2D positions of all stored centroids
                points_array = np.array([roi['pos2d'] for roi in self.roi_centroids])

                # Find the closest stored centroid to the user's right-click
                click_pos = np.array([x, y])
                distances = np.linalg.norm(points_array - click_pos, axis=1)
                closest_pt_idx = np.argmin(distances)
                min_distance = distances[closest_pt_idx]

                DELETION_RADIUS = 15

                # If the click is close enough to a stored centroid, remove it
                if min_distance < DELETION_RADIUS:
                    # Get the coordinates of the point to remove
                    removed_roi = self.roi_centroids.pop(closest_pt_idx)
                    point_to_remove_coords = removed_roi['pos2d'] #points_array[closest_pt_idx]
                    print(f"Removed centroid marker at {point_to_remove_coords}")

                    
                    img_data = self.image_data
                    
                    rx, ry = point_to_remove_coords[0], point_to_remove_coords[1]
                    brush_radius = self.brush_manager.brush_size // 2
                    for j in range(-brush_radius, brush_radius + 1):
                        for i in range(-brush_radius, brush_radius + 1):
                            px, py = rx + i, ry + j
                            if 0 <= px < self.json_object["width"] and 0 <= py < self.json_object["height"]:
                                img_data[py, px] = self.rgb_img[py, px]

                    if self.json_object["is_gs"]:
                        anchor_bbox = removed_roi.get('anchor_bbox', None)
                        if anchor_bbox is not None:
                            x0, y0, x1, y1 = anchor_bbox
                            W_img = self.json_object["width"]
                            H_img = self.json_object["height"]

                            for bx in range(x0 , x1+1):
                                if 0 <= bx < W_img:
                                    if 0 <= y0 < H_img:
                                        img_data[y0, bx] = self.rgb_img[y0, bx]
                                    if 0 <= y1 < H_img:
                                        img_data[y1, bx] = self.rgb_img[y1, bx]
                                
                            for by in range(y0, y1 + 1):
                                if 0 <= by < H_img:
                                    if 0<= x0 < W_img:
                                        img_data[by, x0] = self.rgb_img[by, x0]
                                    if 0 <= x1 < W_img:
                                        img_data[by, x1] = self.rgb_img[by, x1]
                    
                    #remove from centroid_base_view_data
                    key_tuple = removed_roi.get('key_tuple', None)
                    if key_tuple is not None and key_tuple in self.centroid_base_view_data:
                        pts_set = self.centroid_base_view_data[key_tuple][1]
                        pt_tuple = (point_to_remove_coords[0], point_to_remove_coords[1])
                        pts_set.discard(pt_tuple)

                        #If no points left for this view, remove the entry
                        if len(pts_set) == 0:
                            del self.centroid_base_view_data[key_tuple]

                    # Update the displayed image in the GUI
                    dpg.set_value("image", img_data.reshape(-1))

                else:
                    print(f"No centroid marker within {DELETION_RADIUS} pixels to remove (closest was {min_distance:.2f} pixels away).")

            else:
                key_tuple = self._generate_key()
                
                #print(f'image type in mouse_down {type(self.image_data)} {self.image_data.shape}')
                #print(type(self.yaw),type(self.pitch),type(self.distance),type(self.center))
                img_data = self.image_data
                #img_data = img_data.reshape(self.json_object["height"], self.json_object["width"], self.json_object["channels"])

                if key_tuple not in self.segment_data_for_sam:
                    print(f"No points saved for this view yet.")
                    return
                
                labeled_pts = self.segment_data_for_sam[key_tuple][1]
                
                #Combine positive and negative points for search
                all_points = list(labeled_pts['pos']) + list(labeled_pts['neg']) + list(labeled_pts.get('proj', set()))
                if not all_points:
                    print(f"Point set for this view is empty.")
                    return
                
                #Find the closest point to the click
                points_array = np.array(all_points)
                click_pos = np.array([x, y])
                distances = np.linalg.norm(points_array - click_pos, axis=1)

                closest_pt_idx = np.argmin(distances)
                min_distance = distances[closest_pt_idx]
                DELETION_RADIUS = 15

                if min_distance < DELETION_RADIUS:
                    point_to_remove = tuple(points_array[closest_pt_idx])
                    x, y = points_array[closest_pt_idx]

                    #Determine if point is positive or negative and remove accordingly
                    if point_to_remove in labeled_pts['pos']:
                        labeled_pts['pos'].remove(point_to_remove)
                        print(f"[INFO] Removed positive prompt {point_to_remove}.")
                    elif point_to_remove in labeled_pts['neg']:
                        labeled_pts['neg'].remove(point_to_remove)
                        print(f"[INFO] Removed negative prompt {point_to_remove}.")
                    elif point_to_remove in labeled_pts.get('proj', set()):
                        labeled_pts['proj'].discard(point_to_remove)
                        print(f"[INFO] Removed backprojected prompt (point_to_remove)")

                    #Restore image pixels
                    for j in range(-3, 4):
                        for i in range(-3, 4):
                            if (x+i) >= self.json_object["width"] or (x+i) < 0 or (y+j) >= self.json_object["height"] or (y+j) < 0:
                                continue
                            else:
                                #print("y+j, x+i ",y+j, x+i,y,x)
                                img_data[y+j,x+i] = self.rgb_img[y+j,x+i]

                    # If preview was showing, it's now stale (prompt set changed).
                    # Wipe it so the yellow overlay doesn't linger on wrong pixels.
                    if self.sam_preview_active:
                        self.sam_preview_active = False
                        self.sam_preview_mask   = None
                        # img_data already has the dot removed but no yellow — correct base
                    
                    dpg.set_value("image", img_data.reshape(-1))
                    self.segment_data_for_sam[key_tuple][2] = img_data # Save points curated image
                
                else:
                    print(f"No point within {DELETION_RADIUS} pixels to remove (closest was {min_distance:.2f} pixels away).")
    
    # ------------------------------------------------------------------------------------------------------------------------------------
    # SAM Preview helpers                                           
    # ------------------------------------------------------------------------------------------------------------------------------------

    def _get_base_canvas(self):
        """Current annotated canvas (RGB + cyan overlay + prompt dots), no SAM preview."""
        key_tuple = self._generate_key()
        if key_tuple in self.segment_data_for_sam:
            return np.copy(self.segment_data_for_sam[key_tuple][2])
        return np.copy(self.image_data)
    
    def _compose_sam_preview(self, img_data):
        """
        Composite yellow SAM-preview overlay onto img_data (RGBA float32 [0,1]).
        Rendering stack (3-state rule):
        - SAM-only pixels (not committed): yellow tint + yellow outline
        - Overlap pixels (SAM ∩ committed): cyan stays, yellow outline only
        - Committed-only pixels: cyan stays, untouched
        Returns a new RGBA float32 array.
        """
        if self.sam_preview_mask is None:
            return img_data
        
        out = np.copy(img_data)
        H, W = out.shape[:2]

        sam_bin = (self.sam_preview_mask > 0.5).astype(np.uint8) * 255 # (H, W) uint8

        committed_2d = np.zeros((H, W), dtype=bool)
        if self.mask_img is not None and self.testbed.is_segment:
            committed_2d = (self.mask_img > 0.5)
        
        YELLOW = np.array([1.0, 0.9, 0.0, 1.0], dtype=np.float32)
        ALPHA = 0.22

        #Layer 1: yellow tint only where SAM proposes new (not already cyan)
        new_only = (sam_bin > 0) & (~committed_2d)
        out[new_only] = out[new_only] * (1.0 - ALPHA) + YELLOW * ALPHA

        #Layer 2: outline = morphological boundary of SAM mask
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        eroded = cv2.erode(sam_bin, kernel, iterations=2)
        dilated = cv2.dilate(sam_bin, kernel, iterations=3)
        outline = (sam_bin > 0) & (eroded == 0)  # 2-px thick inner boundary
        halo    = (dilated > 0) & (sam_bin == 0) # 1-px outer dark halo

        out[halo,   :3] *= 0.45                  # darken halo for legibility on bright regions
        out[outline] = YELLOW                    # bright yellow on top

        return out

    def toggle_sam_preview(self, sender, app_data):
        """
        Spacebar handler: run SAM on current view's prompts and show/hide the yellow Mask-1 preview overlay.  Does NOT use the async processor (no queue
        interference) — calls sam_pred.get_mask directly for a one-shot preview.
        """
        if not self.json_object.get("is_iterative_mode", False):
            return
        if not self.json_object.get("toggle_state", False): # must be in annotation mode
            return
        if self.is_waiting_for_sam_or_3d:
            print("[Preview] Busy — please wait for current processing to finish.")
            return
        
        # Toggle off
        if self.sam_preview_active:
            self.sam_preview_active = False
            self.sam_preview_mask = None
            dpg.set_value("image", self._get_base_canvas().reshape(-1))
            print("[Preview] Preview hidden")
            return
        
        #Gather prompts for current view
        key_tuple = self._generate_key()
        if key_tuple not in self.segment_data_for_sam:
            print("[Preview] No annotation data for current view yet.")
            return
        
        data         = self.segment_data_for_sam[key_tuple]
        image        = data[0]
        labeled_pts  = data[1]
        all_positive = labeled_pts.get('pos', set()) | labeled_pts.get('proj', set())
        all_negative = labeled_pts.get('neg', set()) | labeled_pts.get('proj_neg', set())

        if not all_positive:
            print("[Preview] No positive prompts — add at least one before previewing.")
            return
        
        # Build / reuse the stable uint8 image for this view.
        # sam_pred caches by id(); we must hand it the SAME object on repeated presses.
        if self._preview_img_cache is None or self._preview_img_cache['key'] != key_tuple:
            raw = data[0]   # float32 [0,1] blended RGB — stable per view
            self._preview_img_cache = {                             
              'key': key_tuple,
              'img': (raw * 255.0).clip(0, 255).astype(np.uint8)
            }
        image_uint8 = self._preview_img_cache['img']   # same object every press → id() hits cache

        # Build point arrays
        pos_arr = np.array(list(all_positive), dtype=np.float32)
        neg_arr = np.array(list(all_negative), dtype=np.float32) if all_negative else np.empty((0, 2), dtype=np.float32)
        
        if len(neg_arr) > 0:
          pts    = np.vstack([pos_arr, neg_arr])                  
          labels = np.hstack([np.ones(len(pos_arr)), np.zeros(len(neg_arr))]).astype(np.float32)
        else:                                                       
          pts, labels = pos_arr, np.ones(len(pos_arr), dtype=np.float32)
        
        print("[Preview] Running SAM for Mask-1 preview…")
        ev_s = torch.cuda.Event(enable_timing=True)
        ev_e = torch.cuda.Event(enable_timing=True)
        ev_s.record()
        masks, scores, _ = self.sam_pred.get_mask(image_uint8, pts, labels)
        ev_e.record()
        torch.cuda.synchronize()
        sam_prev_ms = ev_s.elapsed_time(ev_e) 
        self.timing.record('sam_preview', sam_prev_ms)
        masks = sigmoid(masks)
    
        #print(f"[Preview] SAM done in {1000*(time.time()-t0):.0f}ms mask-1 score={scores[1]:.3f}")
        
        self.sam_preview_mask = masks[1].astype(np.float32) # raw Mask 1, already sigmoid'd
        self.sam_preview_active = True

        composed = self._compose_sam_preview(self._get_base_canvas())
        dpg.set_value("image", composed.reshape(-1))
    
    
    def renderSegmentationSlider(self):
        """                                                                                                                          
        Slider-driven re-segmentation for the iterative (2DGS) path.                                                                 
    --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------─
        Pre-condition: _run_3d_segmentation_update() has already finalized and                                                       
        populated self.render_mask_data (GPU tensors), self.depth_maps_data,                                                         
        self.camera_params_data (4x4 c2w), self.click_depths. We do NOT touch                                                        
        segment_data_for_sam here — no SAM, no per-view aggregation.                                                                 
                                                                                                                                                                                                                                          
        """ 
        if not self.json_object["is_gs"]:                                                                                            
          return                                                                                                                   
        if len(self.render_mask_data) == 0 or len(self.camera_params_data) == 0:                                                     
            print("[Slider] Iterative cache empty — finalize an annotation session first.")                                          
            return                                                                                                                   
                                                                                                                                    
        # 1. Pull live slider values into hyperparams (same set as render_segmentation)                                              
        if dpg.does_item_exist("hp_pct_covered"):                                                                                    
            self.testbed.hyperparams['percent_covered_threshold'] = dpg.get_value("hp_pct_covered")                                  
            self.testbed.hyperparams['SEE_THROUGH_GAP']           = dpg.get_value("hp_see_through")
            self.testbed.hyperparams['COVERAGE_THRESH']           = dpg.get_value("hp_cover_thresh")                                  
            self.testbed.hyperparams['base_tolerance_multiplier'] = dpg.get_value("hp_base_tol")                                     
            self.testbed.pipe.cumulative_weight = float(self.testbed.hyperparams['cumulative_weight'])                               
            print(f"[Slider-HP] pct={self.testbed.hyperparams['percent_covered_threshold']:.3f} "
                    f"see_through={self.testbed.hyperparams['SEE_THROUGH_GAP']:.3f} "
                    f"base_tol={self.testbed.hyperparams['base_tolerance_multiplier']:.3f}")

        self.json_object["render"]      = False
        self.json_object["show_masked"] = True

        nViews = len(self.render_mask_data)

        # 2. Reuse cached per-view tensors. Stack masks on GPU; depths/cams/clicks                                        
        #    are already CPU numpy-friendly from _run_3d_segmentation_update.
        firstMask = self.render_mask_data[0]
        if torch.is_tensor(firstMask):
            masksArr = torch.stack(list(self.render_mask_data), dim=0).to(torch.float32).contiguous()
        else:
            masksArr = np.asarray(self.render_mask_data, dtype=np.float32)

        depthsArr     = np.asarray(self.depth_maps_data,    dtype=np.float32)
        camParamsArr  = np.stack(self.camera_params_data,   axis=0).astype(np.float32)
        clickDepthArr = np.asarray(self.click_depths,       dtype=np.float32)
        thresholdsArr = np.full(nViews, 0.5, dtype=np.float32)
        bgMasksEmpty  = np.empty((0, self.json_object["height"], self.json_object["width"]),
                                dtype=np.float32)

        # 3. Fire the kernel. incremental=False — fresh full replay over the
        #    cached set; we are NOT appending new views like the iterative path is.
        print(f"[Slider] Re-running fusion over {nViews} cached views.")
        startEvent = torch.cuda.Event(enable_timing=True)
        endEvent   = torch.cuda.Event(enable_timing=True)
        startEvent.record()
        try:
            self.testbed.render_segment_multi(
                masks_array=masksArr,
                bg_masks_array=bgMasksEmpty,
                thresholds_array=thresholdsArr,
                depth_maps=depthsArr,
                camera_params=camParamsArr,
                click_depths=clickDepthArr,
                spp=1,
                incremental=False,
            )
        except Exception as e:
            print(f"[Slider] CUDA kernel failed: {e}")
            self.json_object["render"] = True
            return
        endEvent.record()
        torch.cuda.synchronize()
        elapsedMs = startEvent.elapsed_time(endEvent)
        self.timing.record('slider_resegment', elapsedMs)
        print(f"[Slider] Re-segmentation time: {elapsedMs / 1000.0:.6f}s")

        self.testbed.is_segment = True

        # 4. Persist new hyperparams to temp.npz (mirrors lines 3923-3933).
        hpBlob = json.dumps({
            'hyperparams': self.testbed.hyperparams,
            'scene':       os.path.basename(self.testbed.opt.workspace.rstrip('/')),
            'timestamp':   time.strftime('%Y-%m-%d %H:%M:%S'),
            'n_views':     nViews,
            'source':      'slider_rerun',
        }, default=str)
        try:
            existing = dict(np.load('./json_files/temp.npz', allow_pickle=True))
            existing['provenance'] = np.array(hpBlob, dtype=object)
            np.savez('./json_files/temp.npz', **existing)
            print(f"[Slider-PROVENANCE] temp.npz updated "
                    f"pct={self.testbed.hyperparams.get('percent_covered_threshold')} "
                    f"see_through={self.testbed.hyperparams.get('SEE_THROUGH_GAP')} "
                    f"base_tol={self.testbed.hyperparams.get('base_tolerance_multiplier')} "
                    f"cm_weight={self.testbed.hyperparams.get('cumulative_weight')}", flush=True)
        except FileNotFoundError:
            print("[Slider] temp.npz not found — finalize iterative segmentation first.")

        self.json_object["render"] = True
        self.need_update           = True
    
    def save_segmentation_data(self, sender, app_data):
        is_gs = self.json_object['is_gs']
        if is_gs:
            # -- GS backbone: save_grid, bitfield, and per-Gaussian segmentation mask ---
            tb = self.testbed # GaussianSplatttingAdapter
            if not hasattr(tb, 'segmentation_grid_active') or not hasattr(tb, 'segmentation_bitfield'):
                print("[!] No  GS segmentation data to save.")
                return
            if not hasattr(tb, 'seg_override_color'):
                print("[!] No seg_override_color found, run segmentation first")
                return
            
            output_path = os.path.join(self.testbed.opt.workspace, 'checkpoints', 'segmentation_data.pt')
            os.makedirs(os.path.dirname(output_path), exist_ok=True)

            #Per-gaussian bool mask (True = segmented), derived from seg_override_color
            global_segmented_mask = tb.seg_override_color[:, 0] # [N_total]

            torch.save({
                'active_idx'              : tb.active_idx.cpu(),          # int32
                'segmentation_grid_active': tb.segmentation_grid_active.cpu(), # float32
                'n_active'                : int(tb.n_active),
                'bitfield'                : tb.segmentation_bitfield.cpu(),
                'global_segmented_mask'   : global_segmented_mask.cpu(),  #[N_total] float32
                #Metadata needed to rebuid the voxel grid from scratch
                'scene_center':          tb.scene_center.cpu(),
                'bound':                 tb.bound,
                'grid_size':             tb.grid_size,
                'gs_mip':                tb.gs_mip,
                'voxel_size':            tb.voxel_size
            }, output_path)
            print(f"[INFO] GS segmentation data saved to {output_path}")
            print(f"       {global_segmented_mask.sum().item()} segmented / {global_segmented_mask.shape[0]} total Gaussians "
                  f" | n_active={tb.n_active}")
        
        else:

            if self.testbed.trainer.model.segmentation_grid is not None and self.testbed.trainer.model.segmentation_bitfield is not None:
                #Define the output path
                output_path = os.path.join(self.testbed.opt.workspace, 'checkpoints', 'segmentation_data.pt')

                #Ensure the directory exists
                os.makedirs(os.path.dirname(output_path), exist_ok=True)

                #Move both tensors to the CPU
                grid_cpu = self.testbed.trainer.model.segmentation_grid.cpu()
                bitfield_cpu = self.testbed.trainer.model.segmentation_bitfield.cpu()

                #Save the tensor
                torch.save({
                    'grid': grid_cpu,
                    'bitfield': bitfield_cpu,
                }, output_path)

                print(f"[INFO] Segmentation grid and bitfield saved to {output_path}")
            else:
                print("[!] No segmentation data to save.")
        

    def update_camera(self, sender, app_data):
        """Update camera parameters based on UI input"""
        if self.json_object["toggle_state"]:
            if not self.json_object["is_gs"]:
                dpg.set_value("Yaw", self.yaw)
                dpg.set_value("Pitch", self.pitch)
            dpg.set_value("Distance", self.distance)
            return
        
        if self.json_object["is_gs"]:
            self.testbed.gs_cam.center = self.center.copy()

            self.testbed.look_at = self.center
            self.distance = self.testbed.gs_cam.radius
            self.quat = tuple(self.testbed.gs_cam.rot.as_quat())
        
        else:
            if not self.json_object["show_masked"]:
                self.yaw = dpg.get_value("Yaw")
                self.pitch = dpg.get_value("Pitch")
                self.distance = dpg.get_value("Distance")
        
        
            self.testbed.yaw = self.yaw
            self.testbed.pitch = self.pitch
            self.testbed.scale = self.distance
            self.testbed.look_at = self.center

        #print(f'look_at {self.center} ')

        self.json_object["render"] = True
        self.need_update = True
    
    def toggle_negative_prompts(self, sender, app_data):
        """
        Callback to toggle negative prompts mode
        Only active when toggle_state os True (point selection mode)
        """

        if self.json_object["centroid_view"]:
            dpg.set_value("use_negative_prompts", False)
            print("[WARNING] Negative prompts are disabled in centroid view mode.")
            return

        if not self.json_object["toggle_state"]:
            # Disable checkbox if not in point selection mode
            dpg.set_value("use_negative_prompts", False)
            print("[INFO] Negative prompts can only be used in point selection mode.")
            return
        
        use_negative = dpg.get_value("use_negative_prompts")
        self.json_object["use_negative_prompts"] = use_negative

        if use_negative:
            print(f"[INFO] Negative prompt mode ENABLED. Selected points will be treated as negative prompts (background).")
        else:
            print(f"[INFO] Negative prompt mode DISABLED. Selected points will be treated as positive prompts (foreground).")
        
        
    def select_points(self, sender, app_data):
        if self.is_waiting_for_sam_or_3d:
            print("[INFO] Please wait for processing to complete.")
            return

        if self.segmentationComplete:                                                              
            print("[INFO] Segmentation is finished. Restart the GUI to start a new one.")          
            return
        
        if not self.json_object["toggle_state"] and self.json_object["is_iterative_mode"]:
            # Step 1: Find the current centroid view (both backbones).
            anchor_key = self.anchor_views_params[self.current_anchor_index]
            centroid_data = self.centroid_views_for_anchors[anchor_key][self.current_centroid_index]
            
            if not hasattr(self, '_centroid_view_loaded') or not self._centroid_view_loaded:
                # Step 2: First entry. Load the stored pose of this centroid view.
                reqId =  self._load_centroid_view(self.current_anchor_index, self.current_centroid_index, keep_distance=False)
            else:
                # Step 3: Later entry. Keep the user's zoom and rotation (supplementary I.2, step 3).
                # Only move the orbit center back to the centroid point.
                lockedCenter = centroid_data['pos3d']
                with self.lock:
                    self.center = lockedCenter.copy()
                    self.testbed.look_at = lockedCenter.copy()
                    if self.json_object["is_gs"]:
                        self.testbed.gs_cam.center = lockedCenter.copy()
            
                    # Step 4: Request a full-resolution render of the current pose.
                    self.json_object["downscale"] = 1 
                    self.json_object["is_scrolling"] = False
                    self.json_object["render"] = True
                    self.renderReqId += 1
                    reqId = self.renderReqId
                    self.need_update = True

            #Step 5: Wait for the frame of this pose, then copy it into image_data and tuple_val.
            gaussians = getattr(self.testbed, 'gaussians', None)
            nGs = gaussians.get_xyz.shape[0] if gaussians is not None else 0
            maxWait = min(2.0 + max(0, (nGs - 500000) / 500000) * 2.0, 12.0) if self.json_object["is_gs"] else 5.0
            self._wait_and_consume_render(minId=reqId, timeout=maxWait)

        with self.lock:
            self.json_object["toggle_state"] = not self.json_object["toggle_state"]
        
            if self.json_object["toggle_state"]:
                new_label = "select image"
                self.json_object["render"] = False
                    
                dpg.enable_item("remove points")
                dpg.configure_item("Yaw", no_input=True)
                dpg.configure_item("Pitch", no_input=True)
                dpg.configure_item("Distance", no_input=True)

                # Iterative mode: if the camera moved since the last click, the old
                # uncommitted prompts belong to another pose. Delete them.
                if self.json_object.get("is_iterative_mode", False):  
                    currentKey = self._generate_key()                 
                    if (self.activeCentroidKey is not None            
                        and self.activeCentroidKey != currentKey      
                        and self.activeCentroidKey in self.segment_data_for_sam):
                        droppedKey = self.activeCentroidKey           
                        del self.segment_data_for_sam[droppedKey]     
                        self.activeCentroidKey = None                 
                        self._preview_img_cache = None                
                        self.populate_views()                         
                        print(f"[Iterative] Camera moved. Discarded uncommitted entry for {droppedKey}.")

                #This function will not project points in centroid mode
                if not self.json_object["centroid_view"]:
                    dpg.enable_item("use_negative_prompts")
                    print(f'Before populate_iamge() function')
                    self.populate_image()
                else:
                    #Force disable negative prompts checkbox if NOT in centroid_view
                    dpg.disable_item("use_negative_prompts")
                    dpg.set_value("use_negative_prompts", False)
                    self.json_object["use_negative_prompts"] = False
                    print("[INFO] Negative prompts disabled in centroid view mode.")
            else:
                new_label = "add points"
                self.json_object["render"] = True
                self.need_update = True
                dpg.disable_item("remove points")

                # Iterative mode: keep the uncommitted prompts, so they are redrawn when the
                # user presses "add points" again. Edit 1b deletes them if the camera moved.
                if self.json_object.get("is_iterative_mode", False):  
                    self._preview_img_cache = None                    
                else:                                                 
                    self.activeCentroidKey = None

                # Exiting annotation mode: discard any live preview so it doesn't
                # carry over as orphaned state when the user re-enters.
                self.sam_preview_active = False
                self.sam_preview_mask   = None
                self.sam_pred.reset_image_cache()

                dpg.disable_item("use_negative_prompts")  # Also disable when exiting selection mode

                self.json_object["use_negative_prompts"] = False               
                dpg.set_value("use_negative_prompts", False)

                dpg.configure_item("Yaw", no_input=False)
                dpg.configure_item("Pitch", no_input=False)
                dpg.configure_item("Distance", no_input=False)

            dpg.set_item_label("get points", new_label)
    
    def populate_views(self):
        generate_val = ""
        counter = 0
        for keys in self.segment_data_for_sam:
            if self.json_object["is_gs"]:
                # GS key: (quat_tuple, distance, center_tuple)
                quat_str = tuple(round(float(q), 2) for q in keys[0])
                generate_val += f"\nquat:{quat_str} dist:{str(round(keys[1],2))}"

            else:
                generate_val += f"\nyaw: {str(round(keys[0],2))} pitch:{str(round(keys[1],2))} distance:{str(round(keys[2],2))}"
            counter += 1
        
        for keys in self.centroid_base_view_data:

            if self.json_object["is_gs"]:
                # GS key: (quat_tuple, distance, center_tuple)
                quat_str = tuple(round(float(q), 2) for q in keys[0])
                generate_val += f"\nquat:{quat_str} dist:{str(round(keys[1],2))}"
            else:
                generate_val += f"\nyaw: {str(round(keys[0],2))} pitch:{str(round(keys[1],2))} distance:{str(round(keys[2],2))}"
            
            counter += 1
        
        dpg.set_value("views", generate_val)
        print(f'Number of views populated {counter}')
            
    
    def populate_image(self):
        
        if self.json_object["centroid_view"]:
            return
        
        key_tuple = self._generate_key()
        
        img_data = self.tuple_val[4]
        overlay_img_data = self.image_data

        if not self.json_object["is_iterative_mode"]:
            
            if self.json_object.get("is_gs", False):
                pts_2d = self.testbed.project_user_prompts_gs(
                    self.json_object["width"], self.json_object["height"],
                    self.tuple_val[2]
                )
            else:
                pts_2d = self.testbed.project_user_prompts(self.json_object["width"], self.json_object["height"],
                                                    self.tuple_val[2])
            
            print(f'\nImage populated with pts {pts_2d}\n')
            if pts_2d.shape[0] == 0:
                return
            else:
                # if this is the new view then create entry for it
                labeled_pts = {'pos': set(), 'neg': set(), 'proj': set(), 'proj_neg': set()}

                #Generate and store blended image
                rgb = np.copy(img_data[:,:,:3])
                alpha = img_data[:,:,-1][:,:,None]
                #Blend with white background
                background_color = np.ones_like(rgb)  # White background
                rgb_blended = rgb * alpha + background_color * (1 - alpha)
                transpose_img = rgb_blended#.transpose(2,0,1)
                print(f"transpose_img.shape {transpose_img.shape} min {transpose_img.min()} max {transpose_img.max()} {transpose_img.dtype}")

                self.segment_data_for_sam[key_tuple] = [transpose_img, labeled_pts, self.image_data, self.tuple_val[0], self.tuple_val[1], self.tuple_val[2]] #[rgb_blended_image, points selected, image with pts curated, norm_depth_map, norm_density_map, raw_depth_map]
                prev_val = dpg.get_value("views")
                if self.json_object["is_gs"]:
                    quat_str = tuple(round(float(q), 2) for q in self.quat)
                    new_val = prev_val + f"\nquat:{quat_str} dist:{round(self.distance, 2)}"

                else:
                    new_val = prev_val + f"\nyaw: {str(round(self.yaw,2))} pitch:{str(round(self.pitch,2))} distance:{round(self.distance,2)}"
                
                dpg.set_value("views", new_val)
        
                for idx in range(len(pts_2d)):
                    x, y = pts_2d[idx]
                    for j in range(-2, 3):
                        for i in range(-2, 3):
                            if (x+i) >= self.json_object["width"] or (x+i) < 0 or (y+j) >= self.json_object["height"] or (y+j) < 0:
                                continue
                            else:
                                #print("y+j, x+i ",y+j, x+i,y,x)
                                overlay_img_data[y+j,x+i] = self.json_object["stroke_color_proj"]
                    
                    #Storing the other views projected pts for this view
                    self.segment_data_for_sam[key_tuple][1]['pos'].add((x, y))


        else:
            # --- GS Backprojection: auto-populate new centroid views ---
            if (self.json_object.get("is_gs", False) and key_tuple not in self.segment_data_for_sam
                and self.testbed.user_prompts.shape[0] > 0):

                pts_2d_backproj = []
                '''self.testbed.project_user_prompts_gs(
                    self.json_object["width"],
                    self.json_object["height"],
                    self.tuple_val[2],          # raw depth [H, W, N]
                )'''

                #also project negative prompts
                neg_2d_backproj = self.testbed.project_user_negative_prompts_gs(
                    self.json_object["width"],
                    self.json_object["height"],
                    self.tuple_val[2]
                )

                #Create the entry for this new view
                labeled_pts = {'pos': set(), 'neg': set(), 'proj': set(), 'proj_neg': set()}
                rgb = np.copy(img_data[:, :, :3])
                alpha = img_data[:, :, -1][:, :, None]
                background_color = np.ones_like(rgb)
                rgb_blended = rgb * alpha + background_color * (1 - alpha)

                self.segment_data_for_sam[key_tuple] = [
                    rgb_blended, labeled_pts, self.image_data, self.tuple_val[0], self.tuple_val[1],
                    self.tuple_val[2]
                ]
                self.activeCentroidKey = key_tuple

                '''if len(pts_2d_backproj) > 0:
                    print(f"[BACKPROJ] Auto-populating {len(pts_2d_backproj)} points "
                        f"from previous views into new centroid view")
                    for idx in range(len(pts_2d_backproj)):
                        x, y = int(pts_2d_backproj[idx][0]), int(pts_2d_backproj[idx][1])
                        labeled_pts['proj'].add((x, y))

                        #Draw with projected color
                        brush_radius = self.brush_manager.brush_size // 2
                        for j in range(-brush_radius, brush_radius + 1):
                            for i in range(-brush_radius, brush_radius + 1):
                                px, py = x + i, y + j
                                if 0 <= px < self.json_object["width"] and 0 <= py < self.json_object["height"]:
                                    overlay_img_data[py, px] = self.json_object["stroke_color_proj"]'''
                
                if neg_2d_backproj is not None and len(neg_2d_backproj) > 0:
                    print(f"[BACKPROJ] Auto-populating {len(neg_2d_backproj)} negative points")
                    for idx in range(len(neg_2d_backproj)):
                        x, y = int(neg_2d_backproj[idx][0]), int(neg_2d_backproj[idx][1])
                        labeled_pts['proj_neg'].add((x, y))
                        # Draw with negative projected color (e.g dark red)
                        brush_radius = self.brush_manager.brush_size // 2
                        for j in range(-brush_radius, brush_radius + 1):
                            for i in range(-brush_radius, brush_radius + 1):
                                px, py = x+i, y+j
                                if 0<= px < self.json_object["width"] and 0 <= py < self.json_object["height"]:
                                    overlay_img_data[py, px] = [1.0, 0.3, 0.0, 1.0] # orange for proj_neg
                
                # Update views list:
                prev_val = dpg.get_value("views")
                quat_str = tuple(round(float(q), 2) for q in self.quat)
                new_val = prev_val + f"\nquat:{quat_str} dist:{round(self.distance, 2)}"
                dpg.set_value('views', new_val)

            elif (not self.json_object.get("is_gs", False) and key_tuple not in self.segment_data_for_sam      
                    and self.testbed.user_negative_prompts.shape[0] > 0):

                neg_2d_backproj = self.testbed.project_user_negative_prompts(
                    self.json_object["width"],
                    self.json_object["height"],
                    self.tuple_val[2],                                  
                ) 

                labeled_pts = {'pos': set(), 'neg': set(), 'proj': set(), 'proj_neg': set()}
                rgb = np.copy(img_data[:, :, :3])
                alpha = img_data[:, :, -1][:, :, None]                  
                rgb_blended = rgb * alpha + np.ones_like(rgb) * (1 - alpha)

                self.segment_data_for_sam[key_tuple] = [                
                    rgb_blended, labeled_pts, self.image_data,
                    self.tuple_val[0], self.tuple_val[1], self.tuple_val[2],
                ]             
                self.activeCentroidKey = key_tuple                                          
                                        
                if neg_2d_backproj is not None and len(neg_2d_backproj) > 0:
                    print(f"[BACKPROJ-NeRF] Auto-populating {len(neg_2d_backproj)} negative points")
                    brush_radius = self.brush_manager.brush_size // 2
                    for idx in range(len(neg_2d_backproj)):             
                        x, y = int(neg_2d_backproj[idx][0]), int(neg_2d_backproj[idx][1])
                        labeled_pts['proj_neg'].add((x, y))             
                        for j in range(-brush_radius, brush_radius + 1):
                            for i in range(-brush_radius, brush_radius + 1):
                                px, py = x + i, y + j                   
                                if 0 <= px < self.json_object["width"] and 0 <= py < self.json_object["height"]:
                                    overlay_img_data[py, px] = [1.0, 0.3, 0.0, 1.0]

                prev_val = dpg.get_value("views")
                new_val  = (prev_val + f"\nyaw: {str(round(self.yaw,2))} "
                      f"pitch:{str(round(self.pitch,2))} distance:{round(self.distance,2)}")
                dpg.set_value("views", new_val)


            #Populating the image with already curated pts for this image
            if key_tuple in self.segment_data_for_sam:
                pts_2d_pos = list(self.segment_data_for_sam[key_tuple][1]['pos'])
                pts_2d_neg = list(self.segment_data_for_sam[key_tuple][1]['neg'])
                pts_2d_proj = list(self.segment_data_for_sam[key_tuple][1].get('proj', set()))
                pts_2d_proj_neg = list(self.segment_data_for_sam[key_tuple][1].get('proj_neg', set()))
                
                for idx in range(len(pts_2d_pos)):
                    x, y = pts_2d_pos[idx]
                    for j in range(-2, 3):
                        for i in range(-2, 3):
                            if (x+i) >= self.json_object["width"] or (x+i) < 0 or (y+j) >= self.json_object["height"] or (y+j) < 0:
                                continue
                            else:
                                #print("y+j, x+i ",y+j, x+i,y,x)
                                overlay_img_data[y+j,x+i] = self.json_object["stroke_color_pos"]

                for idx in range(len(pts_2d_neg)):
                    x, y = pts_2d_neg[idx]
                    for j in range(-2, 3):
                        for i in range(-2, 3):
                            if (x+i) >= self.json_object["width"] or (x+i) < 0 or (y+j) >= self.json_object["height"] or (y+j) < 0:
                                continue
                            else:
                                #print("y+j, x+i ",y+j, x+i,y,x)
                                overlay_img_data[y+j,x+i] = self.json_object["stroke_color_neg"]
            
                #Draw projected points LAST so green is visible on top
                for idx in range(len(pts_2d_proj)):
                    x, y = pts_2d_proj[idx]
                    for j in range(-2, 3):
                        for i in range(-2, 3):
                            if (x + i) >= self.json_object["width"] or (x + i) < 0 or (y + j) >= self.json_object["height"] or (y + j) < 0:
                                continue
                            else:
                                overlay_img_data[y+j, x+i] = self.json_object["stroke_color_proj"]

                for x, y in pts_2d_proj_neg:                                                                                             
                    for j in range(-2, 3):                                                                                               
                        for i in range(-2, 3):                                                                                           
                            if 0 <= x+i < self.json_object["width"] and 0 <= y+j < self.json_object["height"]:                           
                                overlay_img_data[y+j, x+i] = [1.0, 0.3, 0.0, 1.0]


        dpg.set_value("image", overlay_img_data.reshape(-1))

    def clear_points(self, sender, app_data):
        """
        Clear points intelligently based on mode and view.
        Uses existing centroid_base_view_data for per-view tracking.
        """
        if not self.json_object["toggle_state"]:
            print("[WARNING] Point selection mode is not active.")
            return

        if self.json_object["centroid_view"]:
            key_tuple = self._generate_key()

            if key_tuple not in self.centroid_base_view_data:
                print("[WARNING] No centroid points in current view.")
                return

            #Extract pts for this view
            pts = self.centroid_base_view_data[key_tuple][1]
            num_cleared = len(pts)

            if num_cleared == 0:
                print("[WARNING] No centroid points to clear.")
                return
            
            #get centroid data to remove from global roi_centroids
            points_to_remove = pts.copy()

            #Remove from per-view tracking
            pts.clear()

            #Also remove from global roi_centroids list
            #Find all centroid_data entried that match these points
            for centroid in self.roi_centroids[:]:  #iterate over copy
                if centroid['pos2d'] in points_to_remove:
                    self.roi_centroids.remove(centroid)
            
            print(f"[SUCCESS] Cleared {num_cleared} centroid point(s) from current view.")
            print(f"[INFO] Total centroids globally: {len(self.roi_centroids)}")
        
            # Refresh display
            self.update_camera(None, None)

        else:
            key_tuple = self._generate_key()

            if key_tuple not in self.segment_data_for_sam:
                print("[WARNING] No points in current view.")
                return
            
            #Extract labeled pts
            labeled_pts = self.segment_data_for_sam[key_tuple][1]
            pos_count = len(labeled_pts['pos'])
            neg_count = len(labeled_pts['neg'])
            total_count = pos_count + neg_count

            if total_count == 0:
                print("[WARNING] No points to clear in current view.")
                return
            del self.segment_data_for_sam[key_tuple]

            print(f"[SUCCESS] Cleared {pos_count} positive + {neg_count} negative prompts")
            print(f"[INFO] Global 3D user_prompts preserved.")

            # Preview is based on now-deleted prompts — wipe it and restore clean canvas.
            if self.sam_preview_active:
                self.sam_preview_active = False
                self.sam_preview_mask   = None
                self._preview_img_cache = None
            # update_camera() bails early in toggle_state mode, so push the base
            # canvas ourselves (RGB + cyan 3D overlay, no dots, no yellow).
            dpg.set_value("image", self.image_data.reshape(-1))
            
            self.update_camera(None, None)
            self.populate_views()

    def fibonacci_next_view(self):
        if not self.json_object["render"] and not self.json_object["is_gs"]:
            print("\nRendering is disabled. Enable rendering to suggest next view.\n")
            return
        with self.lock:
            max_view_count = self.testbed.fibonacci_top_k_views if self.json_object['fibonacci_top5_toggle'] else self.testbed.fibonacci_total_views
            if self.testbed.fibonacci_view_counter == max_view_count - 1:
                print(f'[INFO] Encountered last view of the fibonacci sphere')
                return
            
            self.testbed.fibonacci_view_counter += 1
            view_count = self.testbed.fibonacci_view_counter
            if self.json_object['fibonacci_top5_toggle']:
                view_count = self.testbed.ranked_indices[view_count]

            if self.json_object["is_gs"]:
                # GS:  set precomputed W2C directly, trigger re-render
                self.testbed.set_fibonacci_view(view_count)    
                print(f'Fibonacci view set: {view_count}')     
                self.center = self.testbed.gs_cam.center.copy()                                        
                self.need_update = True
            else:
                self.yaw = self.testbed.anchor_trajectory[view_count]['yaw']
                self.pitch = self.testbed.anchor_trajectory[view_count]['pitch']
                #Update UI sliders
                dpg.set_value("Yaw", self.yaw)
                dpg.set_value("Pitch", self.pitch)

            self.distance = self.testbed.anchor_trajectory[view_count]['scale']
            #look_at stays the same

            dpg.set_value("Distance", self.distance)
        
            if not self.json_object["is_gs"]:
                self.update_camera(None, None)
    
    def fibonacci_prev_view(self):
         if not self.json_object["render"] and not self.json_object["is_gs"]:
            print("\nRendering is disabled. Enable rendering to suggest next view.\n")
            return
         with self.lock:
            if self.testbed.fibonacci_total_views > 0:
                if self.testbed.fibonacci_view_counter == 0:
                    print(f"\nYou are at the first generated fibonacci view.\n")
                    return
                
                self.testbed.fibonacci_view_counter -= 1
                view_count = self.testbed.fibonacci_view_counter
                print(f"Loading fibonacci view {view_count}/{self.testbed.fibonacci_total_views}")

                if self.json_object['fibonacci_top5_toggle']:
                    view_count = self.testbed.ranked_indices[view_count]

                if self.json_object["is_gs"]: 
                    self.testbed.set_fibonacci_view(view_count)
                    self.center = self.testbed.gs_cam.center.copy()
                    self.need_update = True
                else:
                    self.yaw = self.testbed.anchor_trajectory[view_count]['yaw']
                    self.pitch = self.testbed.anchor_trajectory[view_count]['pitch']    
                    
                    #Update UI sliders
                    dpg.set_value("Yaw", self.yaw)
                    dpg.set_value("Pitch", self.pitch)
                
                self.distance = self.testbed.anchor_trajectory[view_count]['scale']
                dpg.set_value("Distance", self.distance)

                if not self.json_object["is_gs"]:
                    self.update_camera(None, None)
            else:
                print(f'[INFO] Fibonacci views does not exist')

    def toggle_fibonacci_views(self):
        """
        Toggles between displaying fibonacci top-5 or helix trajectory path views
        default: top-5 True
        """
        self.json_object['fibonacci_top5_toggle'] = not self.json_object['fibonacci_top5_toggle']
        self.testbed.fibonacci_view_counter = -1
        dpg.set_value("toggle_fibonacci", self.json_object['fibonacci_top5_toggle'])
        print(f'Toggling action performed')
        self.fibonacci_next_view()
    
    def toggle_centroid_mode(self):
        if self.segmentationComplete:                                                              
            print("[INFO] Segmentation is finished. Restart the GUI to start a new one.")          
            return

        if self.json_object["centroid_view"]:
             dpg.set_item_label("start_centroid_selection", "Start Centroid Selection")
             dpg.enable_item("generate_from_centroids")
             print(f"Centroid selection mode is OFF. Stored {len(self.roi_centroids)} centroids.")
             self.json_object["centroid_view"] = False
        else:
            dpg.set_item_label("start_centroid_selection", "Stop Centroid Selection")
            dpg.disable_item("generate_from_centroids")
            print("Centroid selection mode is ON. Click on the object to mark parts for zoom views.")
            self.json_object["centroid_view"] = True
    
    
    def generate_views_from_centroids(self):
        if not self.roi_centroids:
            print("No centroids were selected")
            return
        
        if self.json_object["centroid_view"]:
            print(f"Centroid view selection is still enabled.")
            return

        if self.segmentationComplete:                                                              
            print("[INFO] Segmentation is finished. Restart the GUI to start a new one.")          
            return

        st = time.time()
        print(f'Generating crop views based on the centroids.')
        
        #------ Clear previous iterative state
        self.anchor_views_params = [] #list of unique anchor view identifiers
        self.centroid_views_for_anchors = {} #Dict: anchor_key → [list of centroid view data]
        self.current_anchor_index = -1 # track which anchor we are annotating
        self.current_centroid_index = -1 #Track which centroid of current anchor
        self.collected_masks_all.clear() #All SAM masks collected so far
        self.masks_pending_for_3d_update.clear() # masks waiting for 3D segmentation
        self.render_mask_data.clear() # weighted masks passed as i/p to segmentation kernel
        self.depth_maps_data.clear() #depth maps i/p to segmentation kernel
        self.camera_params_data.clear() # camera params i/p to the segmentation kernel
        self.is_waiting_for_sam_or_3d = False # Flag: is processing happening?
        self.anchor_view_keys_processed.clear() # Whcih anchors finished procesing
        self.testbed.is_segment = False # Reset segmentation state
        self.activeCentroidKey = None

        #-----Group centroids by their anchor view -------
        centroids_by_anchor = defaultdict(list)
        for roi in self.roi_centroids:
            #create unique key for this anchor view based on camera params
            anchor_key = roi['key_tuple']
            centroids_by_anchor[anchor_key].append(roi)
        
        self.anchor_views_params = list(centroids_by_anchor.keys()) #Store the order of anchors

        if not self.anchor_views_params:
            print("[ERROR] Could not group centroids by anchor view.")
            return

        #----- Generate centroid views and store structured data -------
         #----- Strategy 1 already computed r_initial per roi in _add_point_at_coord -----
        #----- Strategy 2: iterative occlusion-aware probe -----
        n_anchors = len(self.anchor_views_params)
        n_centroids = sum(len(v) for v in centroids_by_anchor.values())
        print(f"Generating centroid views for {n_anchors} anchor(s) "
              f"({n_centroids} centroids)...")
        
        total_centroid_views = 0

        # ================================================================
        #  GS BRANCH
        # ================================================================
        if self.json_object["is_gs"]:
            # Step 1: Unproject ALL rois to 3D first (needed before Strategy 2)
            for anchor_key in self.anchor_views_params:
                self.centroid_views_for_anchors[anchor_key] = []
                for roi in centroids_by_anchor[anchor_key]:
                    if roi.get('pos3d') is None:
                        target_3d_point, _ = self.testbed.unproject_single_point(
                            roi['pos2d'],
                            roi['depth_map'],
                            roi['c2w'],
                            self.json_object["width"],
                            self.json_object["height"]
                        )
                        roi['pos3d'] = target_3d_point[0]
                        print(f"target_3d_point {roi['pos3d']}")
            
            # Step 2: Strategy 2 occlusion-aware radius selection for all rois at once
            all_rois = [roi for rois in centroids_by_anchor.values() for roi in rois]
            t_s2 = time.time()
            s2_results = generate_centroid_views(
                rois_with_pos3d = all_rois,
                render_fn       = self.testbed.render_depth_probe,
                build_pos_fn    = self.testbed.gs_cam.build_pose,
                gaussians       = self.testbed.gaussians,
                fovX            = self.testbed.fovX,
                fovY            =  self.testbed.fovY,
                W               = self.json_object["width"],
                H               = self.json_object["height"]
            )
            t_s2_elapsed = time.time() - t_s2
            print(f"[Strategy2] All probe renders done in {t_s2_elapsed:.2f}s")

            #Step 3: Map Strategy 2 results _ centroid_views_for_anchors
            for res in s2_results:
                roi           = res['roi']
                anchor_key    = roi['key_tuple']
                chosen_radius = res['chosen_radius']

                centroid_key_tuple = (
                    roi['quat'],
                    round(chosen_radius, self.KEY_FLOAT_PRECISION),
                    tuple(np.round(roi['pos3d'], self.KEY_FLOAT_PRECISION))
                )
                
                centroid_view_data =  {
                    'key'         : centroid_key_tuple,
                    'c2w'         : res['chosen_w2c'],
                    'anchor_key'  :  anchor_key,
                    'pos3d'       : roi['pos3d'],
                    'anchor_pos2d': roi['pos2d'],
                    'anchor_quat' : roi['quat']
                }
                self.centroid_views_for_anchors[anchor_key].append(centroid_view_data)
                total_centroid_views += 1

            '''anchor_quat = roi['quat']
            rot = ScipyRotation.from_quat(list(anchor_quat))
            
            if z_depth is None:
                raise ValueError("z_depth is required to set the zoom_distance")
            
            r_initial = roi.get('r_initial', self.testbed.gs_cam.radius)
            zoom_radius = round(r_initial, self.KEY_FLOAT_PRECISION)
            centroid_c2w = self.testbed.gs_cam.build_pose(rot, target_3d_point[0], zoom_radius=zoom_radius)
            
            centroid_key_tuple = tuple([
                anchor_quat,
                zoom_radius,
                tuple(np.round(roi['pos3d'], self.KEY_FLOAT_PRECISION))
            ])

            centroid_view_data = {
                'key': centroid_key_tuple,
                'c2w': centroid_c2w,
                'anchor_key': anchor_key,
                'pos3d': roi['pos3d'],
                'anchor_pos2d': roi['pos2d'],
                'anchor_quat': anchor_quat
            }'''


        # ================================================================
        #  NeRF BRANCH
        # ================================================================
        else:
            t_s2_elapsed = 0.0
            zoom_radius = round(self.json_object["centroid_zoom"], self.KEY_FLOAT_PRECISION)

            for anchor_idx, anchor_key in enumerate(self.anchor_views_params):
                self.centroid_views_for_anchors[anchor_key] = []
                
                for centroid_idx, roi in enumerate(centroids_by_anchor[anchor_key]):
                    #unproject the 2D point to 3D
                    target_3d_point, _ = self.testbed.unproject_single_point(
                        roi['pos2d'],
                        roi['depth_map'],
                        roi['c2w'],
                        self.json_object["width"],
                        self.json_object["height"]
                    )
                    print(f'target_3d_point {target_3d_point} {target_3d_point.shape}')
                    # Store the calculated 3D point back into the dictionary
                    roi['pos3d'] = target_3d_point[0] if target_3d_point.ndim > 1 else target_3d_point
                    
                    centroid_c2w = self.testbed.orbit_to_c2w(roi['yaw'], roi['pitch'], zoom_radius, roi['pos3d'])
                    print(f'new camera position {centroid_c2w[0:3, 3]}')
                    #self.crop_views.append(c2w)
                    #Create a unique key for this centroid view
                    centroid_key_tuple = tuple([
                        roi['yaw'], roi['pitch'], zoom_radius, tuple(np.round(roi['pos3d'], self.KEY_FLOAT_PRECISION))
                    ])

                    #Store all necessary data for this centroid view
                    centroid_view_data = {
                        'key': centroid_key_tuple,
                        'c2w': centroid_c2w,
                        'anchor_key': anchor_key,
                        'pos3d': roi['pos3d'],
                        'anchor_pos2d': roi['pos2d'],
                        'anchor_yaw': roi['yaw'],
                        'anchor_pitch': roi['pitch']
                    }
                    self.centroid_views_for_anchors[anchor_key].append(centroid_view_data)
                    total_centroid_views += 1

        # ================================================================                                                           
        #  Timing report + UI update (shared)                                                                                        
        # ================================================================
        total_elapsed = time.time() - st
        
        
        #print(f'Crop views generated, User can select pts in novel views')
        print(f"Generated {total_centroid_views} centroid views across {n_anchors} anchors _ total={total_elapsed:.2f}s (Strategy 2 "
              f"probes={t_s2_elapsed:.2f}s, overhead={total_elapsed - t_s2_elapsed:.2f}s)")
        #print(f'Anchor view params {self.anchor_views_params}')
        #print(f'centroid_views_for_anchors {len(self.centroid_views_for_anchors)}')

        # --- Initialize State & Update UI ---
        if total_centroid_views > 0:
            self.current_anchor_index = 0
            self.current_centroid_index = 0 # Start before the first one

            dpg.configure_item('finalize_and_next_button', show=True)
            self.json_object["is_iterative_mode"] = True
            self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
            self.timing.markViewPresented()

        
            if self.json_object['fibonacci_sphere_view']:
                dpg.configure_item('fibonacci_next_view', show=False)
                dpg.configure_item('fibonacci_prev_view', show=False)
                dpg.configure_item("toggle_fibonacci", show=False)
            
            dpg.disable_item("generate_from_centroids")
            dpg.disable_item("start_centroid_selection") # Can't add more centroids now
        
        else:
            print("[ERROR] Failed to generate any centroid views.")
            # Re-enable centroid selection?
            dpg.enable_item("start_centroid_selection")
    
    def _finalize_and_save_annotations(self):
        """Enqueue 2D data for SAM processing"""
        if self.current_anchor_index < 0 or self.current_centroid_index < 0:
            print(f"Finalize called without valid anchor/centroid index")
            return False, None
        
        current_anchor_key = self.anchor_views_params[self.current_anchor_index]
        if current_anchor_key not in self.centroid_views_for_anchors: return False, None

        # ----- Get the sepcific centroid view data --------
        try:
            centroid_data = self.centroid_views_for_anchors[current_anchor_key][self.current_centroid_index]

            if self.json_object["is_gs"]:
                #Update c2w to reflect user's orbited view
                current_quat = tuple(round(float(q), self.KEY_FLOAT_PRECISION) for q in self.testbed.gs_cam.rot.as_quat())
                current_radius = round(self.testbed.gs_cam.radius, self.KEY_FLOAT_PRECISION)
                centroid_data['c2w'] = self.testbed.gs_cam.pose # Current W2C
                centroid_data['anchor_quat'] = current_quat
                centroid_data['key'] = (
                    current_quat,
                    current_radius,
                    tuple(np.round(centroid_data['pos3d'], self.KEY_FLOAT_PRECISION))
                )
            else:
                # NeRF: update the key and pose to the user's current view (zoom and rotation).
                centroid_data['key'] = self._generate_key()
                centroid_data['anchor_yaw'] = self.yaw
                centroid_data['anchor_pitch'] = self.pitch
                centroid_data['c2w'] = self.testbed.orbit_to_c2w(self.yaw, self.pitch, self.distance, self.center)



            centroid_key = centroid_data['key']
            data_dict_to_use = self.segment_data_for_sam
        except (IndexError, KeyError):
            print(f"[ERROR] Could not find data for anchor {self.current_anchor_index}, centroid {self.current_centroid_index}")
            return False, None

        if centroid_key not in data_dict_to_use:
            print(f'data_dict_to_use {data_dict_to_use.keys()}')
            print(f"[WARN] No annotation data found for key {centroid_key}. Skipping SAM enqueue.")
            # Maybe create an empty entry if needed? For now, skip.
            return False, centroid_key # Return key even if skipped
        
        mask_prompt_logits = None

        #------ Prepare Mask Prompt Logits if avail -----
        '''if self.mask_img is not None:
            print(f"Preparing mask prompt for view {centroid_key}")
            try:
                binary_mask_low_res = cv2.resize(
                    self.mask_img,
                    (256, 256),
                    interpolation=cv2.INTER_NEAREST
                )
                #Convert binary mask to logit format
                eps = 1e-6
                mask_prompt_logits = np.log((binary_mask_low_res + eps) / (1 - binary_mask_low_res + eps))
                mask_prompt_logits = mask_prompt_logits[np.newaxis, : , :]
            except Exception as e:
                print(f"[ERROR] Failed to prepare mask prompt logits: {e}")
                mask_prompt_logits = None # Fallback to no prompt on error
            finally:
                # --- Clear the stored binary mask ---
                self.current_mask_prompt_binary = None'''

        try:
            # --- Trigger Background SAM ---
            # Reuse the SpaceBar-preview uint8 image if available.
            # Passing the exact same ndarray object gives id() match in sam_pred.get_mask
            # → set_image is skipped (ViT-H forward pass already done at preview time).
            _pending_uint8 = getattr(self, '_pending_sam_image_uint8', None)
            if _pending_uint8 is not None:                      
                image_for_sam = _pending_uint8
                self._pending_sam_image_uint8 = None  # consume; prevent stale reuse
                print(f"[SAM] Reusing SpaceBar preview embedding for {centroid_key}")
            else:                                               
                image_for_sam = data_dict_to_use[centroid_key][0]  # float32 → uint8 inside enqueue_view

            labeled_pts = data_dict_to_use[centroid_key][1]   # {'pos': set(), 'neg': set()}

            # Enqueue view data for SAM processing using centroid_key as view_id
            all_positive = labeled_pts.get('pos', set()) | labeled_pts.get('proj', set())
            all_negative = labeled_pts.get('neg', set()) | labeled_pts.get('proj_neg', set())
            self.sam_processor.enqueue_view(centroid_key, image_for_sam, all_positive, all_negative if all_negative else set(), 
                                            mask_prompt_logits=mask_prompt_logits)
            print(f"[AsyncSAM] Enqueued centroid view {centroid_key}")

            return True, centroid_key # Indicate success and return the key
        
        except Exception as e:
            print(f"[ERROR] Failed to enqueue annotations for {centroid_key}: {e}")
            import traceback
            traceback.print_exc()
            return False, centroid_key

    
    def finalize_and_suggest_next(self,sender, app_data):
        tCommitWall = time.time()
        if self.is_waiting_for_sam_or_3d:
            print("[INFO] Please wait for processing to complete.")
            return

        if not self.json_object.get("is_iterative_mode", False):
            return
        
        # Clear any live preview before committing and moving to next view
        # If the user pressed SpaceBar, sam_pred already ran set_image for this view.
        # Capture the uint8 image now so enqueue_view can pass the same object,
        # giving a cache hit in _process_sam_loop → ViT-H set_image is skipped.
        _preview_img_uint8 = (                                  
            self._preview_img_cache['img']                      
            if self._preview_img_cache is not None
            else None                                           
        )
        self.sam_preview_active = False
        self.sam_preview_mask   = None
        self._preview_img_cache = None
        # Only reset the SAM embedding when there was no preview.
        # When preview ran, the embedding is still valid for this exact view.
        if _preview_img_uint8 is None:
            self.sam_pred.reset_image_cache()
        # Stash for _finalize_and_save_annotations to consume.
        self._pending_sam_image_uint8 = _preview_img_uint8
       
        #--- Finalize current view and enqueue SAM task ----
        success, finalized_view_id = self._finalize_and_save_annotations()

        if not success and finalized_view_id is None:
            print("[ERROR] Cannot proceed, failed to finalize current view.")
            return

        is_gs = self.json_object["is_gs"]

        if is_gs:
            self.timing.begin_view()
            _lp = (self.segment_data_for_sam.get(finalized_view_id, [None, {}])[1]
                     if finalized_view_id is not None else {})
            self.timing.markViewCommitted(
                posUser=len(_lp.get('pos', set())),
                negUser=len(_lp.get('neg', set())),
                posProj=len(_lp.get('proj', set())),
                negProj=len(_lp.get('proj_neg', set())),
                tCommit=tCommitWall)
            
            t0 = time.time()
            self.is_waiting_for_sam_or_3d = True

            # 1. Wait for the SAM task we just enqueued to finish
            self.sam_processor.wait_for_completion()
            t1 = time.time()
            print(f"[TIMING] SAM wait: {t1 - t0:.3f}s")
            self._collect_new_masks() # SAM result is guaranteed to be in result_queue now
            t2 = time.time()
            if finalized_view_id is not None:
                sam_ms = self.sam_processor._per_view_sam_ms.pop(finalized_view_id, None)
                if sam_ms is not None:
                    self.timing.record('sam_final', sam_ms)

            print(f"[TIMING] Collect masks: {t2 - t1:.3f}s")

            # 2. Determine navigation state
            current_anchor_key = self.anchor_views_params[self.current_anchor_index]
            num_centroids = len(self.centroid_views_for_anchors[current_anchor_key])
            is_last_centroid = (self.current_centroid_index == num_centroids - 1)

            # Run CUDA kernel for every centroid view after the first
            
            update_ok = self._run_3d_segmentation_update()
            t3 = time.time()
            print(f"[TIMING] CUDA kernel: {t3 - t2:.3f}s")
            if update_ok:
                #self.dumpIntermediateCheckpoint()
                if is_last_centroid:
                    self.anchor_view_keys_processed.add(current_anchor_key)
                self.masks_pending_for_3d_update.clear()
                if len(self.render_mask_data) > 0:
                    self.testbed.is_segment = True
                    print(f"[GS] 3D segmentation updated with {len(self.render_mask_data)} masks")
            else:
                print("[ERROR] 3D segmentation update failed.")
            
            self.is_waiting_for_sam_or_3d = False

            #--- Backprojecting Step: unproject this view's positive prompts to 3D ---
            if finalized_view_id is not None and finalized_view_id in self.segment_data_for_sam:
                pos_pts = list(self.segment_data_for_sam[finalized_view_id][1].get('pos', set()))
                neg_pts = list(self.segment_data_for_sam[finalized_view_id][1].get('neg', set()))
                raw_depth = self.segment_data_for_sam[finalized_view_id][5] # [H, W, N]
                median_depth = raw_depth[..., 6]
                w2c = self.testbed.gs_cam.pose

                if pos_pts:    
                    self.testbed.save_3d_points_gs(pos_pts, median_depth, w2c)
                    print(f"[BACKPROJ] Unprojected {len(pos_pts)} pos prompts to 3D")
                if neg_pts:
                    self.testbed.save_3d_negative_points_gs(neg_pts, median_depth, w2c)
                    print(f"[BACKPROJ] Unprojected {len(neg_pts)} neg prompts to 3D")

            # 4. Navigate to next view
            if is_last_centroid:
                self.current_anchor_index += 1
                if self.current_anchor_index >= len(self.anchor_views_params):
                    print("All anchor views processed!")
                    self._exit_annotation_mode()
                    return
                else:
                    self.current_centroid_index = 0
                    self._centroid_view_loaded = False  # Reset for new centroid
                    reqId = self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
                    # --- Backproject previous prompts into new view ---                                                         
                    if self._wait_and_consume_render(minId=reqId):        
                          self.populate_image()                  
                    print(f"Moved to Anchor {self.current_anchor_index}, Centroid 0.")
            else:
                self.current_centroid_index += 1
                self._centroid_view_loaded = False  # Reset for new centroid
                reqId = self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
                # --- Backproject previous prompts into new view ---                                                             
                if self._wait_and_consume_render(minId=reqId):            
                    self.populate_image()
                print(f"Moved to Anchor {self.current_anchor_index}, Centroid {self.current_centroid_index}.")

            self.timing.markViewPresented()
            t4 = time.time()
            print(f"[TIMING] Load next view: {t4 - t3:.3f}s")
            print(f"[TIMING] Total button-to-view: {t4 - t0:.3f}s")
            
            return

        # ---- NeRF: existing async pipeline with min_masks_for_update gate ----
        self.timing.begin_view()
        _lp = (self.segment_data_for_sam.get(finalized_view_id, [None, {}])[1]
                 if finalized_view_id is not None else {})
        self.timing.markViewCommitted(
            posUser=len(_lp.get('pos', set())),
            negUser=len(_lp.get('neg', set())),
            posProj=len(_lp.get('proj', set())),
            negProj=len(_lp.get('proj_neg', set())),
            tCommit=tCommitWall)
        #-- Check for newly completed SAM masks
        self._collect_new_masks() # Update self.collected_masks_all and self.masks_pending_for_3d_update

        if (not self.json_object.get("is_gs", False) and finalized_view_id is not None
            and finalized_view_id in self.segment_data_for_sam):     
            neg_pts = list(self.segment_data_for_sam[finalized_view_id][1].get('neg', set()))
            if neg_pts:                                                 
                self.testbed.save_3d_negative_points(                   
                    self.segment_data_for_sam,
                    self.json_object["width"],                          
                    self.segment_data_for_sam[finalized_view_id][5],  # raw_depth_map
                    self.json_object["height"],
                    finalized_view_id,                                   
                )
                print(f"[BACKPROJ-NeRF] Promoted {len(neg_pts)} neg prompts to 3D")

        #--- Determine next step ------
        current_anchor_key = self.anchor_views_params[self.current_anchor_index]
        num_centroids_for_anchor = len(self.centroid_views_for_anchors[current_anchor_key])
        is_last_centroid_for_anchor = (self.current_centroid_index == num_centroids_for_anchor - 1)

        
        MIN_MASKS_FOR_UPDATE = getattr(self.testbed.opt, 'min_masks_for_update', 3)
        trigger_by_mask_count = len(self.masks_pending_for_3d_update) >= MIN_MASKS_FOR_UPDATE
        
        print(f'centroid_idx {self.current_centroid_index} is_last_centroid {is_last_centroid_for_anchor} ')

        if is_last_centroid_for_anchor or trigger_by_mask_count:

            if  is_last_centroid_for_anchor:
                print(f"last centroid for anchor {self.current_anchor_index} processed")
            else:
                print(f"[NeRF] Pending masks reached threshold {MIN_MASKS_FOR_UPDATE}.")

            #-- Trigger 3D Update ------
            self.is_waiting_for_sam_or_3d = True

            print("Waiting for pending SAM tasks...")
            self.sam_processor.wait_for_completion()
            self._collect_new_masks() #Collect results while waiting  
            
            update_successful = self._run_3d_segmentation_update() # Uses pending masks

            if update_successful:
                #self.dumpIntermediateCheckpoint()
                if is_last_centroid_for_anchor:
                    self.anchor_view_keys_processed.add(current_anchor_key)
                self.masks_pending_for_3d_update.clear() # Clear pending set
                self.activeCentroidKey = None

                if len(self.render_mask_data) > 0:
                    self.testbed.is_segment = True
                    print(f"3D Segmentation updated with {len(self.render_mask_data)} masks")
            else:
                print("[ERROR] 3D segmentation update failed.")

            self.is_waiting_for_sam_or_3d = False # Unblock UI

            # Kernel just committed and is_segment may have flipped to True. Any render
            # that was queued or in-flight during the SAM wait captured the OLD is_segment
            # value at render_adapter.py:1232 and is now stale. Drop it so the next
            # _wait_and_consume_render() blocks for the FRESH overlay render that
            # _load_centroid_view() is about to trigger.
            if update_successful and self.testbed.is_segment:               
                with self.lock:            
                    self.render_buffer = None                               
                    self.need_update   = False
                # Stash a flag so the next render *must* be fresh (set by _load_centroid_view).
                print("[NeRF] Render buffer invalidated post-kernel; waiting for overlay-mode render.")

            #------ Move to next Anchor-------
            if is_last_centroid_for_anchor:
                self.current_anchor_index += 1
                if self.current_anchor_index >= len(self.anchor_views_params):
                    print(f"All anchor views processed!")
                    self._exit_annotation_mode()
                    return
            
                else:
                    self.current_centroid_index = 0
                    
                    self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
                    if self._wait_and_consume_render():
                        self.populate_image() 
                    print(f"Moved to Anchor {self.current_anchor_index}, Centroid 0.")
            
            else:
                # ---- Move to Next Centroid within the Same Anchor
                self.current_centroid_index += 1
                self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
                if self._wait_and_consume_render():
                    self.populate_image() 
                print(f"Moved to Anchor {self.current_anchor_index}, Centroid {self.current_centroid_index}.")

        
        else:
            # ---- Move to Next Centroid within the Same Anchor
            self.current_centroid_index += 1

            self._load_centroid_view(self.current_anchor_index, self.current_centroid_index)
            if self._wait_and_consume_render():
                    self.populate_image()
            print(f"Moved to Anchor {self.current_anchor_index}, Centroid {self.current_centroid_index}.")

        self.timing.markViewPresented()
    
    def _collect_new_masks(self):
        """ Helper to collect masks"""
        ready_masks = self.sam_processor.get_ready_masks()
        if ready_masks:
            self.collected_masks_all.update(ready_masks)
            newly_ready_ids = set(ready_masks.keys())
            self.masks_pending_for_3d_update.update(newly_ready_ids)
    
    def dumpIntermediateCheckpoint(self, tag='centroid'):
        """
        Persist the segmentation state after a processed view so the
        IoU-vs-view and IoU-vs-clicks curves can be rebuilt offline.
        Mirrors save_segmentation_data() but stores only what changes
        per view. Its own cost is charged to the logger as overhead.
        """
        tDumpStart = time.perf_counter()
        try:
            tb = self.testbed
            t = self.timing
            checkpointDir = os.path.join(tb.opt.workspace,
                                        'intermediate_checkpoints', t.runId)
            os.makedirs(checkpointDir, exist_ok=True)
            outPath = os.path.join(
                checkpointDir,
                f'obj{t.objectId:02d}_view{t._view_idx:03d}.pt')

            payload = {
                'runId'      : t.runId,
                'scene'      : t.scene,
                'objectId'   : int(t.objectId),
                'viewIdx'    : int(t._view_idx),
                'tag'        : tag,
                'cumPosUser' : int(t.clickTotals['posUser']),
                'cumNegUser' : int(t.clickTotals['negUser']),
                'cumPosProj' : int(t.clickTotals['posProj']),
                'cumNegProj' : int(t.clickTotals['negProj']),
            }

            if self.json_object['is_gs']:
                  if not hasattr(tb, 'seg_override_color'):
                      return
                  segMask = tb.seg_override_color[:, 0].bool()
                  payload.update({
                      'backbone'       : '2dgs',
                      'segGaussianIdx' : torch.nonzero(segMask, as_tuple=False)
                                              .squeeze(1).to(torch.int32).cpu(),
                      'nTotal'         : int(segMask.numel()),
                      'nSegmented'     : int(segMask.sum().item()),
                      'n_active'       : int(getattr(tb, 'n_active', 0)),
                      'grid_size'      : tb.grid_size,
                      'voxel_size'     : tb.voxel_size,
                      'gs_mip'         : tb.gs_mip,
                      'bound'          : tb.bound,
                      'scene_center'   : tb.scene_center.cpu()
                  })
            else:
                model = tb.trainer.model
                if model.segmentation_bitfield is None:
                    return
                payload.update({
                    'backbone' : 'nerf',
                    'bitfield' : model.segmentation_bitfield.cpu(),
                })

            torch.save(payload, outPath)
            print(f"[CKPT] {os.path.basename(outPath)} "
                f"seg={payload.get('nSegmented', 'n/a')}", flush=True)

        except Exception as e:
            print(f"[CKPT][WARN] checkpoint dump skipped: {e}", flush=True)
        finally:
            self.timing.addOverhead(
                (time.perf_counter() - tDumpStart) * 1000.0)

    def _run_3d_segmentation_update(self):
        """Prepares data and calls the CUDA kernel using pending masks."""
        if not self.masks_pending_for_3d_update:
            print(f"[INFO] No new masks pending for 3D update.")
            return True #Mothing to do
        

        bg_masks_for_kernel = [] #if using background mask

        print(f"Preparing data for {len(self.masks_pending_for_3d_update)} views for kernel.")
        n_before = len(self.render_mask_data)   # snapshot before this call's additions

        #iterate only through the masks pending update
        processed_count = 0
        for view_id in list(self.masks_pending_for_3d_update):
            
            masks, scores, _ = self.collected_masks_all[view_id]
            masks = sigmoid(masks)
            data_list = self.segment_data_for_sam[view_id]
            click_depths = []
            if self.json_object["is_gs"]:
                current_distance = view_id[1]
                #Collect depths at all centroid prompt points
                all_positive = data_list[1].get('pos', set()) | data_list[1].get('proj', set())

                #No positive prompts -> discard this view's mask and skip
                if not all_positive:
                    print(f'[3D-Update] Skipping view {view_id} — no positive prompts')
                    self.masks_pending_for_3d_update.discard(view_id)
                    processed_count += 1
                    continue

                # Reject views where SAM mask 1 confidence is too low to trust
                mask1_score = float(scores[1])
                if mask1_score < 0.5:
                    print(f'[3D-Update] Skipping view {view_id} — poor SAM mask 1 score ({mask1_score:.3f} < 0.5)')
                    self.masks_pending_for_3d_update.discard(view_id)
                    processed_count += 1
                    continue


                for (px, py) in all_positive:
                    d = data_list[5][py, px, 6] # median depth channel
                    click_depths.append(d)
                click_depths.append(data_list[5][self.json_object['height'] // 2, self.json_object['width'] // 2, 6])
                click_depths = np.array(click_depths)
                print(f"[GS-Segment] Click depths: min={click_depths.min():.2f}, max={click_depths.max():.2f}, n_points={len(click_depths)}")
                self.click_depths.append([click_depths.min(), click_depths.max(), current_distance])
            else:
                current_distance = view_id[2]
            
            img_idx = len(self.render_mask_data)
            print(f'current_distance {current_distance}')
            

            #---Apply depth weighting
            if self.json_object['is_gs']:
                # GS: CLick-depth aware mask
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)
                sam_mask_gpu = torch.as_tensor(masks[1],            dtype=torch.float32, device=self.testbed.device)
                depth_med_gpu = torch.as_tensor(data_list[5][:, :, 6], dtype=torch.float32, device=self.testbed.device)
                click_d_gpu  = torch.as_tensor(click_depths,        dtype=torch.float32, device='cuda')
                ev_s.record()
                _, val = multi_click_anchored_bbox_depth_weight(
                    sam_mask_gpu, depth_med_gpu, click_d_gpu, device=self.testbed.device
                )
                ev_e.record()
                torch.cuda.synchronize()
                self.timing.record('depth_weight', ev_s.elapsed_time(ev_e))
                self.render_mask_data.append(val) # stays as torch.Tensor on GPU
            
            else:
                #NeRF pipeline
                # NeRF: always use SAM mask 1, independent of camera distance              
                evS = torch.cuda.Event(enable_timing=True)
                evE = torch.cuda.Event(enable_timing=True)
                samMaskIdx = 1
                samMaskGpu = torch.as_tensor(masks[samMaskIdx], dtype=torch.float32, device=self.testbed.device)
                DepthGpu = torch.as_tensor(data_list[3], dtype=torch.float32, device=self.testbed.device)
                evS.record()
                invDepthGpu = 1.0 - DepthGpu
                valGpu = samMaskGpu * invDepthGpu
                evE.record()
                torch.cuda.synchronize()
                self.timing.record('depth_weight', evS.elapsed_time(evE))
                self.render_mask_data.append(valGpu)
            

            
            if not self.json_object["is_gs"]:
                params = []
                params.extend([view_id[0], view_id[1], view_id[2], view_id[3][0], view_id[3][1], view_id[3][2]])
                self.camera_params_data.append(params)
            else:
                # GS: reconstruct c2w from quaternion + distance + center
                quat_tuple = view_id[0]    # (x, y, z, w)
                distance   = view_id[1]    # orbital radius
                center_tuple = view_id[2]  # (cx, cy, cz)

                rot = ScipyRotation.from_quat(list(quat_tuple))
                R_c2w = rot.as_matrix().astype(np.float32)
                center = np.array(center_tuple, dtype=np.float32)

                #Reconstruct c2w using the same orbit logic as GSOrbitCamera
                w2c = self.testbed.gs_cam._orbit_to_w2c(R_c2w, distance, center)
                c2w = np.linalg.inv(w2c).astype(np.float32) # [4, 4]
                self.camera_params_data.append(c2w)
            
            self.depth_maps_data.append(self.segment_data_for_sam[view_id][5])

            processed_count += 1
        
        # Guard: check whether any data was actually appended, not just whether views were iterated. All views can be skipped (no pos prompts / low
        # confidence) while processed_count > 0 — the old guard missed this.
        n_added = len(self.render_mask_data) - n_before 
        if n_added == 0:
            print("[WARN] All pending views were skipped (no positive prompts or low confidence). Kernel not called.")
            self.masks_pending_for_3d_update.clear() # Clear if none were valid
            return True # Technically not a failure
    
        #Convert lists to numpy arrays — delta only for GS, full for NeRF
        if self.json_object["is_gs"]:                                                                                            
            # Only the NEW views added in this call                                                                              
            new_items = self.render_mask_data[n_before:]
            if torch.is_tensor(new_items[0]):
                masks_np = torch.stack(new_items, dim=0).to(torch.float32).contiguous()  # stays on GPU
            else:
                masks_np =  np.asarray(new_items,   dtype=np.float32)
            
            depths_np      = np.array(self.depth_maps_data[n_before:],    dtype=np.float32)
            click_depths_np = np.array(self.click_depths[n_before:],      dtype=np.float32)
            # GS: camera_params_data is list of 4x4 c2w matrices
            cam_params_np  = np.stack(self.camera_params_data[n_before:], axis=0).astype(np.float32)
            thresholds_np  = np.full(len(self.camera_params_data[n_before:]), 0.5, dtype=np.float32)
            use_incremental = True
        else:
            if len(self.render_mask_data) > 0 and torch.is_tensor(self.render_mask_data[0]):
                masks_np = torch.stack(list(self.render_mask_data), dim=0).to(torch.float32).contiguous().cpu().numpy()
            else:
                masks_np = np.array(self.render_mask_data, dtype=np.float32)
            depths_np = np.array(self.depth_maps_data, dtype=np.float32)
            click_depths_np = np.array(self.click_depths, dtype=np.float32)
            #bg_masks_np = .. (if used)
            #NeRF: camera_params_data is list of [yaw, pitch, dist, cx, cy, cz]
            cam_params_np = np.array(self.camera_params_data, dtype=np.float32)
            thresholds_np  = np.full(len(self.camera_params_data), 0.5, dtype=np.float32)    
            use_incremental = False
        

        #----Call the CUDA kernel ----
        print(f"Calling CUDA kernel: total={len(self.render_mask_data)} masks, delta={masks_np.shape[0]} new")
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        #Record the start event in the CUDA stream
        start_event.record()
        try:
            self.testbed.render_segment_multi(
                masks_array=masks_np,
                bg_masks_array=np.empty((0, self.json_object["height"], self.json_object["width"]), dtype=np.float32)  , # No bg masks for now
                thresholds_array=thresholds_np,
                depth_maps=depths_np,
                camera_params=cam_params_np,
                click_depths=click_depths_np,
                spp=1,
                incremental=use_incremental
            )

            #Record the end event in the CUDA stream
            end_event.record()

            #Wait for the events to be recorded
            torch.cuda.synchronize()
            elapsed_time_ms = start_event.elapsed_time(end_event)

            self.timing.record('fusion_bundle', elapsed_time_ms)
            return True # Success
        except Exception as e:
            print(f"[ERROR] CUDA kernel execution failed: {e}")
            return False # Failure
    
    def _load_centroid_view(self, anchor_idx, centroid_idx, keep_distance=False):
        """Loads the specified centroid view into the GUI.
        keep_distance: Controls the flexibility of user can adjust zoom while interactive segmentation
        """
        self.activeCentroidKey = None
        if hasattr(self.testbed, 'timing_record_render'):
            self.testbed.timing_record_render = True # arm one-shot timer for the upcoming render
        try:
            anchor_key = self.anchor_views_params[anchor_idx]
            centroid_data = self.centroid_views_for_anchors[anchor_key][centroid_idx]
            centroid_key = centroid_data['key']
            c2w = centroid_data['c2w']
            self.mask_img = None
        
            with self.lock:
                self.c2w = c2w
                #Update internal state
                self.current_anchor_index = anchor_idx
                self.current_centroid_index = centroid_idx
                self.center = centroid_data['pos3d']

                if self.json_object["is_gs"]:
                    anchor_quat = centroid_data['anchor_quat']
                    self.testbed.gs_cam.rot = ScipyRotation.from_quat(list(anchor_quat))
                    self.quat = anchor_quat

                    if not keep_distance:
                        self.distance = centroid_key[1]
                        self.testbed.gs_cam.radius = self.distance
                        self.testbed.c2w = c2w
                    
                    self.testbed.gs_cam.center = self.center.copy()
                    self.testbed.look_at = self.center
                    dpg.set_value("Distance", self.distance)

                    #Clear fibonacci override so centroid/orbit camera renders
                    if hasattr(self.testbed, 'fibonacci_active'):
                        self.testbed.fibonacci_active = False

                else:    
                    self.yaw = centroid_data['anchor_yaw']
                    self.pitch = centroid_data['anchor_pitch']
                    if not keep_distance:
                        self.distance = centroid_key[2]
                        self.testbed.c2w = c2w

                    #Update UI sliders
                    dpg.set_value("Yaw", self.yaw)
                    dpg.set_value("Pitch", self.pitch)
                    dpg.set_value("Distance", self.distance)
                    self.testbed.yaw = self.yaw
                    self.testbed.pitch = self.pitch
                    self.testbed.scale = self.distance
                    self.testbed.look_at = self.center
                
                print(f'Going inside update_camera in _load_centroid_view center {self.center}')
                self.json_object['render']= True
                self.renderReqId += 1          # new pose, new ticket
                reqId = self.renderReqId
                self.need_update = True
                self._centroid_view_loaded = True
            
            return reqId
               
        
        except (IndexError, KeyError) as e:
            print(f"[ERROR] Failed to load centroid view: Anchor {anchor_idx}, Centroid {centroid_idx} {e}")

    def _wait_and_consume_render(self, minId=None, timeout=2.0):
        """
        Wait until the frame rendered for camera request `minId` is available, then
        make sure image_data / tuple_val hold it so populate_image() uses the new depth.

        DearPyGui runs callbacks on a worker thread, so the main loop keeps running and
        may consume that frame first. In that case the frame is already displayed and
        tuple_val already holds it, so we return immediately instead of waiting.
        Frames rendered for an older request (stale pose) are ignored.
        minId=None keeps the previous behavior (accept any frame).
        """
        tStart = time.perf_counter()
        deadline = time.monotonic() + timeout
        
        while time.monotonic() < deadline:
            with self.lock:
                fresh = (self.render_buffer is not None and
                           (minId is None or self.renderBufferId >= minId))
                if fresh:
                    #Consume immediately while we hold the lock
                    self.image_data = self.render_buffer[0] if not self.testbed.is_segment else self.render_buffer[5]
                    self.rgb_img = np.copy(self.render_buffer[0])
                    self.mask_img = self.render_buffer[4] if self.testbed.is_segment else None
                    normalized_depth_map = (normalize_map_gs(self.render_buffer[2]) if self.json_object["is_gs"]
                                        else normalize_map(self.render_buffer[2]))
                    self.tuple_val = [
                    normalized_depth_map,
                    self.render_buffer[3],
                    self.render_buffer[1],
                    self.render_buffer[2],
                    self.render_buffer[0],
                    self.render_buffer[4],
                    self.render_buffer[5]
                    ]
                    dpg.set_value(self.texture_id, self.image_data.flatten())
                    self.lastConsumedId = self.renderBufferId
                    self.render_buffer = None
                    self.timing.record('renderWait', (time.perf_counter() - tStart) * 1000.0)
                    return True
                if minId is not None and self.lastConsumedId >= minId:
                    # main loop already displayed this frame and set tuple_val/image_data
                    self.timing.record('renderWait', (time.perf_counter() - tStart) * 1000.0)
                    return True
            
            time.sleep(0.002)
       
        print(f"[WARN] _wait_and_consume_render timed out after {timeout}s")
        self.timing.record('renderWait', (time.perf_counter() - tStart) * 1000.0)                                                     
        return False
    
    def _exit_annotation_mode(self):

        if hasattr(self.testbed, 'timing_record_render'):
            self.testbed.timing_record_render = False
        
        with self.lock:
            self.json_object["is_iterative_mode"] = False
            dpg.configure_item("finalize_and_next_button", show=False)
            #dpg.enable_item("generate_from_centroids")
            #dpg.enable_item("start_centroid_selection") 

            # Discard any active SAM preview — session is ending.
            self.sam_preview_active = False
            self.sam_preview_mask   = None
            self._preview_img_cache = None

            self.center = self.testbed.look_at

            if self.json_object["is_gs"]:
                self.testbed.gs_cam.rot = ScipyRotation.from_quat(list(self.initial_quat))
                self.quat = self.initial_quat
                self.testbed.gs_cam.radius = self.initial_distance
                self.testbed.gs_cam.center = np.array(self.initial_center).copy()
                self.testbed.look_at = self.initial_center
                self.distance = self.initial_distance
                self.center = self.initial_center
                
            
            else:

                #Update UI sliders
                dpg.set_value("Yaw", self.initial_yaw)
                dpg.set_value("Pitch", self.initial_pitch)

                self.testbed.yaw = self.initial_yaw
                self.testbed.pitch = self.initial_pitch
                self.testbed.scale = self.initial_distance
                self.testbed.look_at = self.initial_center

                self.yaw = self.initial_yaw
                self.pitch = self.initial_pitch
                self.scale = self.initial_distance
                self.center = self.initial_center
            
            dpg.set_value("Distance", self.initial_distance)


            self.json_object['render'] = True
            self.need_update = True

            self.timing.record('_marker_hp_snapshot', 0.0)  # zero-time marker, just shows up as a log line
            print(f"[PROVENANCE] scene={self.timing.scene} "                
                    f"pct={self.testbed.hyperparams.get('percent_covered_threshold')} "
                    f"see_through={self.testbed.hyperparams.get('see_through_gap')} "
                    f"base_tol={self.testbed.hyperparams.get('base_tolerance_multiplier')} "
                    f"cm_weight={self.testbed.hyperparams.get('cumulative_weight')}", flush=True)
        
        if self.json_object["toggle_state"]:      # leave prompt mode only if we are in it
            self.select_points(None, None)
        self._lockAnnotationUI()

    def _lockAnnotationUI(self):
      """Segmentation is finished: no more prompts or anchor views can be added."""
      self.segmentationComplete = True
      for tag in ("generate_from_centroids", "start_centroid_selection"):
          if dpg.does_item_exist(tag):
              dpg.configure_item(tag, show=False)
      for tag in ("get points", "remove points", "use_negative_prompts"):
          if dpg.does_item_exist(tag):
              dpg.disable_item(tag)
      if dpg.does_item_exist("finalize_and_next_button"):
          dpg.configure_item("finalize_and_next_button", show=False)


    def _threaded_render_loop(self):
        while not self.exit_event.is_set():
            if self.need_update and self.json_object["render"]:
                with self.lock:
                    current_downscale = self.json_object["downscale"]
                    self.need_update = False
                    servedId = self.renderReqId  # pose request this render serves

                #-----Perform the slow render ---
                #print(f"\nStarting render with downscale = {current_downscale}")
                tuple_val = self.testbed.render(
                    width=self.json_object["width"],
                    height=self.json_object["height"],
                    spp=1,  # Samples per pixel,
                    downscale=current_downscale, #generate low-res while mouse moving
                    linear=False,
                    render_depth=True,
                    render_density=True
                )

                # -- Safely store the result ----
                with self.lock:
                    self.render_buffer = tuple_val
                    self.renderBufferId = servedId  # ticket this frame was rendered for
            
            time.sleep(0.01) # Prevent busy waiting
        
    def run(self):
        """Main render loop"""
        last_render_time = time.time()
        
        self.render_thread.start()

        render_interval = 0.05  # seconds (10 FPS)
        while dpg.is_dearpygui_running():
            
            if self.json_object["is_scrolling"] and (time.time() - self.json_object["last_scroll_time"] > self.json_object["scroll_timeout"]):
                self.json_object["is_scrolling"] = False
                with self.lock:
                    self.json_object["downscale"] = 1
                    self.need_update = True
                #print(f"SCROLL ENDED: downscale set to 1, update queued.")


            
            with self.lock:
                if self.render_buffer:
                    self.image_data = self.render_buffer[0] if not self.testbed.is_segment else self.render_buffer[5]
                    self.rgb_img = np.copy(self.render_buffer[0])
                    self.mask_img = self.render_buffer[4] if self.testbed.is_segment else None
                    normalized_depth_map = normalize_map_gs(self.render_buffer[2]) if self.json_object["is_gs"] else normalize_map(self.render_buffer[2])
                    self.tuple_val = [normalized_depth_map, self.render_buffer[3], self.render_buffer[1], self.render_buffer[2], self.render_buffer[0], self.render_buffer[4], self.render_buffer[5]]
                    
                    #dpg.set_value(self.texture_id, self.image_data)
                    dpg.set_value(self.texture_id, self.image_data.flatten())
                    self.lastConsumedId = self.renderBufferId  # ticket of the frame now on screen
                    self.render_buffer = None # Clear the buffer
            
            dpg.render_dearpygui_frame()

        
        self.exit_event.set() # Signal the render thread to exit
        self.render_thread.join()
        try:
            self.timing.setViewCounts(
                nAnchorsTotal=len(self.anchor_views_params),
                nAnchorsProcessed=len(self.anchor_view_keys_processed),
                nAnchorClicks=len(self.roi_centroids or []),
                nCentroidsTotal=sum(len(v) for v in
                                    self.centroid_views_for_anchors.values()),
                nCentroidsPerAnchor='|'.join(
                    str(len(self.centroid_views_for_anchors.get(k, [])))
                    for k in self.anchor_views_params),
            )
        except Exception as e:
            print(f"[TIMING][WARN] view counts unavailable: {e}", flush=True)    
        self.timing.summary()
        dpg.destroy_context()

if __name__ == "__main__":
    # Example usage
    renderer = NGPGUI()
    
    renderer.update_camera(None, None)
    renderer.need_update = True

    #print('reached here2')
    renderer.run()
