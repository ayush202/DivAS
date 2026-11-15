import threading
import queue
import torch
import numpy as np

class ASyncSAMProcessor:
    def __init__(self, sam_predictor_instance):
        """
        Initializes the asynchronous SAM processor.

        Args:
            sam_predictor_instance: An initialized instance of your Sam_predictor class.
        """
        self.sam_predictor = sam_predictor_instance
        self.task_queue = queue.Queue() #Queue for (viewid, image, pos_points, neg_points)
        self.result_queue = queue.Queue() # Queue for (viewid, (masks, scores, logits))
        self.processing_thread = None
        self.stop_event = threading.Event() #Used to signal th thread to stop
        self.is_running = False
        self.current_task_id = None
    
    def start_background_processing(self):
        """ Starts the background thread for SAM processing"""
        if self.is_running:
            print(f"[ASyncSAM] Processor already running.")
            return

        self.stop_event.clear()
        self.processing_thread = threading.Thread(
            target=self._process_sam_loop,
            daemon=True, # Allows program to exit even if thread is running
        )
        self.processing_thread.start()
        self.is_running = True
        print("[AsyncSAM] Background SAM processor started.")

    def stop_background_processing(self):
        """Signals the background thread to stop and waits for it to finish"""
        if not self.is_running:
            print("[AsyncSAM] Processor is not running.")
            return
        
        print("[AsyncSAM] Stopping background processor...")
        self.stop_event.set()
        if self.processing_thread:
            self.processing_thread.join() #Wait for the thread to complete
        
        self.is_running = False
        print("[AsyncSAM] Background processor stopped.")
    
    def enqueue_view(self, view_id, image, pos_points_set, neg_points_set, mask_prompt_logits=None):
        """
        Adds a view's data to the queue for SAM processing
        
        Args:
            view_id: A unique identifier for the view (e.g., the key_tuple).
            image: The RGB image (numpy array, HxWx3, uint8 or float 0-1).
            pos_points_set: A set of (x, y) tuples for positive prompts.
            neg_points_set: A set of (x, y) tuples for negative prompts.
            mask_prompt_logits: A 1xHxW np.ndarray where (H=W=256)
        """

        if not self.is_running:
            print("[AsyncSAM] Error: Processor is not running. Cannot enqueue.")
            return
        
        #Convert sets to numpy arrays for SAM predictor
        pos_points = np.array(list(pos_points_set)) if pos_points_set else np.empty((0, 2))
        neg_points = np.array(list(neg_points_set)) if neg_points_set else np.empty((0, 2))

        # --- Combine points and create labels for SAM ---
        if pos_points.shape[0] > 0 and neg_points.shape[0] > 0:
            points = np.vstack([pos_points, neg_points])
            labels = np.hstack([np.ones(len(pos_points)), np.zeros(len(neg_points))])
        elif pos_points.shape[0] > 0:
            points = pos_points
            labels = np.ones(len(pos_points))
        elif neg_points.shape[0] > 0:
            points = neg_points
            labels = np.zeros(len(neg_points))
        else:
            print(f"[AsyncSAM] Warning: No points provided for view {view_id}. Skipping.")
            return # Don't enqueue if no points

        # Ensure image is uint8 [0, 255] if needed by your predictor
        if image.dtype != np.uint8:
             image_uint8 = (image * 255.0).clip(0, 255).astype(np.uint8)
        else:
             image_uint8 = image

        self.task_queue.put((view_id, image_uint8, points, labels, mask_prompt_logits))
        # print(f"[AsyncSAM] Queued view {view_id} for SAM processing.")
    
    def get_ready_masks(self):
        """
        Retrieves all completed SAM results from the result queue without blocking.

        Returns:
            dict: A dictionary {view_id: (masks, scores, logits)} for completed tasks.
                  Returns an empty dict if no results are ready.
        """
        ready_masks = {}
        while not self.result_queue.empty():
            try:
                view_id, result_data = self.result_queue.get_nowait()
                ready_masks[view_id] = result_data
                # print(f"[AsyncSAM] Dequeued result for view {view_id}")
            except queue.Empty:
                break # Should not happen with while loop condition, but good practice
        return ready_masks
    
    def get_all_results(self):
        """Waits for the queue to empty and returns all results collected so far."""
        # This might be needed before the final segmentation step
        # WARNING: This can block if the queue never empties! Add timeout?
        print("[AsyncSAM] Waiting for all pending SAM tasks to complete...")
        self.task_queue.join() # Blocks until all tasks enqueued before this call are done
        print("[AsyncSAM] All tasks processed.")
        return self.get_ready_masks()

    def is_idle(self):
        """Checks if the task queue is empty and no task is currently processing."""
        return self.task_queue.empty() and self.current_task_id is None
    
    def wait_for_completion(self):
        """Block until all enqueued tasks have finished processing.                                                              
        Uses Queue.join() which waits for every put() to be matched by a task_done().                                            
        No race condition _ this is the thread-safe way."""
        self.task_queue.join()
    
    def _process_sam_loop(self):
        """The main loop executed by the background thread."""
        while not self.stop_event.is_set():
            try:
                # Wait for a task, with a timeout to allow checking the stop_event
                view_id, image, points, labels, mask_input_logits = self.task_queue.get(timeout=0.1)
                self.current_task_id = view_id # Mark as processing
                # print(f"[AsyncSAM] Processing view {view_id}...")
                ev_s = torch.cuda.Event(enable_timing=True)
                ev_e = torch.cuda.Event(enable_timing=True)

                # --- Call your actual SAM predictor ---
                # Ensure your predictor instance is thread-safe if necessary,
                # although typically prediction is okay if using separate contexts/streams.
                ev_s.record()
                masks, scores, logits = self.sam_predictor.get_mask(image, points, labels, mask_input_logits)
                # ---
                ev_e.record()
                torch.cuda.synchronize()
                sam_ms = ev_s.elapsed_time(ev_e)

                if not hasattr(self, '_per_view_sam_ms'):
                    self._per_view_sam_ms = {}
                self._per_view_sam_ms[view_id] = sam_ms

                print(f"[AsyncSAM] Finished view {view_id} in {sam_ms:.1f}ms. Putting result...")
                self.result_queue.put((view_id, (masks, scores, logits)))
            
            except queue.Empty:
                # No task available, just loop again and check stop_event
                self.current_task_id = None
                continue
            except Exception as e:
                print(f"[AsyncSAM] Error processing task for view {self.current_task_id}: {e}")
                # Optionally put an error marker in the result queue
                # self.result_queue.put((self.current_task_id, None)) # Indicate failure
            finally:
                if self.current_task_id:
                     self.task_queue.task_done() # Signal that this task is complete
                self.current_task_id = None # Mark as not processing

        print("[AsyncSAM] Processing loop exiting.")