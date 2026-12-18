import logging
import numpy as np
import cv2

try:
    from decord import VideoReader
    DECORD_AVAILABLE = True
except:
    DECORD_AVAILABLE = False

logger = logging.getLogger(__name__)

def read_video(video_path, total_frames, indices_to_take=None):
    global DECORD_AVAILABLE
    duration = -1
    if DECORD_AVAILABLE:
        vr = VideoReader(video_path, num_threads=1)
        fps = np.around(vr.get_avg_fps())
        num_frames = len(vr)
        duration = vr.get_frame_timestamp(num_frames-1)[-1]
        use_cv2 = False
    if not DECORD_AVAILABLE or duration < 0:
        use_cv2 = True
        vr, duration = read_webm_video(video_path, return_duration=True)
    frame_start = 0
    frame_end = len(vr) - 1
    frames_to_take = np.linspace(frame_start, frame_end, total_frames).astype(int)

    if indices_to_take is not None:
        frames_to_take = frames_to_take[indices_to_take]
    if not use_cv2:
        frames = [vr[i].asnumpy()[None] for i in frames_to_take]
    else:
        frames = [vr[i][None] for i in frames_to_take]
    frames = np.concatenate(frames, axis=0)
    return frames


def read_webm_video(webm_file_path, return_duration=False):
    cap = cv2.VideoCapture(webm_file_path)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)

    # Check if the video file was opened successfully
    if not cap.isOpened():
        print("Error: Could not open the video file.")
        exit()

    frames = []

    # Read and store each frame in a list
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        #convert to rgb
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame[None])

    # Release the VideoCapture object
    cap.release()

    # Convert the list of frames to a NumPy array
    video_array = np.concatenate(frames, axis=0)
    if return_duration:
        return video_array, duration

    return video_array


def loader_worker_init_fn(dataset):
    """
    Create init function passed to pytorch data loader.
    Args:
        dataset (torch.utils.data.Dataset): the given dataset.
    """
    return None
