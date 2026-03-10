import napari
from magicgui import magicgui
from qtpy.QtCore import QObject, Signal
import numpy as np
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import cpu_count
import time
from scipy import ndimage
from cc3d import connected_components
from collections import deque

# Layer dict contains mask information for global access
# Structure for foci is {layer_name: [([(z,y,x), (z,y,x), ...], nucleus_id), ...]} where each tuple is a focus and contains its coordinates and associated nucleus ID
# For nuclei, the structure is {layer_name: [[(z,y,x), (z,y,x), ...], ...]} where each list is a nucleus containing its foci coordinates
class NucLayer:
    def __init__(self, coords, image, channel, threshold, min_size, max_size, remove_edges):
        self.coords = coords
        self.image = image
        self.channel = channel
        self.threshold = threshold
        self.min_size = min_size
        self.max_size = max_size
        self.remove_edges = remove_edges
        self.daughter_foci = list()  # To keep track of foci layers associated with this nuclei layer
        self.daughter_layers = list()  # To keep track of any layers associated with this nuclei layer, e.g. normalised images

class FociLayer:
    def __init__(self, coords, image, channel, threshold, min_size):
        self.coords = coords
        self.image = image
        self.channel = channel
        self.threshold = threshold
        self.min_size = min_size
        self.nucleus = None  # To keep track of associated nucleus, if any
        self.daughter_layers = list()  # To keep track of any layers associated with this foci layer, e.g. subfoci layers

class NormalisedLayer:
    def __init__(self, image, channel, nucleus, quartile):
        self.image = image
        self.channel = channel
        self.nucleus = nucleus  # To keep track of the nucleus layer this normalised image is associated with
        self.quartile = quartile

layer_dict = dict()





############################ FUNCTIONS ############################

# At the end of an object finding function, a callback is requiered to process the results into a final mask to add to the viewer
# The callback runs in the background thread, so it cannot modify the viewer directly
# Instead, it emits a signal with the final mask, which is connected to a function that runs in the main thread and adds the mask to the viewer

########## Image processing functions ##########
def nucleate(dflist, threshold=200, min_size=3000, max_size=np.inf, remove_edges=False):
    """
    Identifies nuclei in 3D image data using scipy.ndimage.label for connected component analysis.
    This optimized version returns a final integer label mask directly for fast viewing.
    Args:
        dflist (np.ndarray): 3D image data.
        threshold (int): Intensity threshold.
        min_size (int): Minimum nucleus size.
        max_size (int): Maximum nucleus size.
    Returns:
        An integer-labeled NumPy array where each unique integer corresponds to a valid nucleus.
    """
    # Threshold the image to create a binary mask
    mask = dflist > threshold

    # Label connected components (nuclei)
    labeled, num_features = connected_components(mask, connectivity=6, return_N=True)

    if remove_edges:
        # exclude edge objects by first creating an edge mask
        edge_mask = np.zeros_like(mask, dtype=bool)
        edge_mask[:, 0, :]  = True  # Front face (along axis 1)
        edge_mask[:, -1, :] = True  # Back face
        edge_mask[:, :, 0]  = True  # Left face (along axis 2)
        edge_mask[:, :, -1] = True  # Right face 
        # create an exclusion masks of the labels to remove, then set those labels to 0 in the labeled image
        exclude = np.unique(labeled[edge_mask])
        exclude = exclude[exclude != 0]
        to_remove = np.isin(labeled, exclude)
        labeled[to_remove] = 0
        num_features = labeled.max()

    if num_features == 0:
        return labeled # Return empty labeled array

    # Calculate sizes of each labeled object
    object_sizes = np.bincount(labeled.ravel())[1:]

    # Create a boolean mask for labels that are within the size range
    size_mask = (object_sizes >= min_size) & (object_sizes <= max_size)

    # Create a remapping array. This array will map old labels to new, contiguous ones.
    # Invalid labels will be mapped to 0.
    remapping_array = np.zeros(num_features + 1, dtype=np.int32)
    
    # Directly map the valid labels (where size_mask is True) to a new contiguous range.
    valid_label_count = np.sum(size_mask)
    remapping_array[1:][size_mask] = np.arange(1, valid_label_count + 1)
    
    # Apply the remapping to the original labeled image. This is a very fast lookup operation.
    final_labeled_mask = remapping_array[labeled]
    return final_labeled_mask
def masked_intensity3d(image_data, label_mask, quantile=0.5):
    """
    Calculates a specified quantile intensity for each object in a label mask.

    Args:
        image_data (np.ndarray): The 3D intensity image.
        label_mask (np.ndarray): The 3D integer label mask (e.g., from nucleate).
        quantile (float): The quantile to compute, between 0 and 1. 
                          0.5 is the median, 0.2 is the 20th percentile, etc.

    Returns:
        dict: A dictionary mapping each label ID to its quantile intensity.
    """
    # Find the slices for the bounding box of each object.
    # This is much faster than finding all coordinates.
    object_slices = ndimage.find_objects(label_mask)

    # Get the unique labels present in the mask, excluding background (0)
    unique_labels = label_mask.max()

    if unique_labels == 0:
        return {}

    intensities = {}
    for label_id in range(1, unique_labels + 1):
        # Get the bounding box slice for the current label
        # object_slices is indexed from 0, but labels start at 1
        slic = object_slices[label_id - 1]
        
        # Extract the pixels from the image and the mask within the bounding box
        image_box = image_data[slic]
        mask_box = label_mask[slic]
        
        # Get the intensity values only for the pixels belonging to the current label
        label_pixels = image_box[mask_box == label_id]
        
        # Calculate the specified percentile and store it
        intensities[label_id] = np.percentile(label_pixels, quantile * 100)

    return intensities
def background_normalisation(dflist, nuclei, quartile=0.5, mean=False):
    newdf = np.copy(dflist).astype(np.float32)  # Start with original data

    # If nuclei is the output of nucleate, it's an integer-labeled mask
    # Use masked_intensity3d_new to get quantile intensity for each nucleus label
    intensities = masked_intensity3d(dflist, nuclei, quantile=quartile)

    # Subtract background for each nucleus label
    unique_labels = nuclei.max()
    label_slices = ndimage.find_objects(nuclei)
    for label in range(1, unique_labels + 1):
        sl = label_slices[label - 1]  # label indices start at 1
        if sl is None:
            continue
        mask = nuclei[sl] == label
        # Subtract the intensity from all pixels in this nucleus
        newdf[sl][mask] -= intensities[label]

    return newdf
def findfoci3d(dflist, threshold=50, min_size=200, nuclei=False):
    """
    Identifies foci within nuclei regions in a 3D image.
    This is an optimized version that avoids looping over each nucleus.
    """
    # 1. Create a binary mask of all pixels above the focus threshold.
    foci_pixels = dflist > threshold

    # 2. Keep only the pixels that are also inside a nucleus.
    foci_in_nuclei_mask = foci_pixels & (nuclei > 0)

    # 3. Label all potential foci across the entire image at once.
    labeled_foci, num_foci = connected_components(foci_in_nuclei_mask, connectivity=6, return_N=True)

    if num_foci == 0:
        return np.zeros_like(nuclei, dtype=np.int32)

    # 4. Calculate the size of each focus.
    foci_sizes = np.bincount(labeled_foci.ravel())[1:]

    # 5. Create a mask for foci that meet the minimum size requirement.
    valid_size_mask = foci_sizes >= min_size

    # 6. Remap the labels to create a final mask with contiguous IDs, filtering out small foci.
    remapping_array = np.zeros(num_foci + 1, dtype=np.int32)
    valid_foci_count = np.sum(valid_size_mask)
    remapping_array[1:][valid_size_mask] = np.arange(1, valid_foci_count + 1)
    final_foci_mask = remapping_array[labeled_foci]

    return final_foci_mask
def subfoci3d(dflist, foci, threshold=2000, min_size=100, lims=[6,2160,2160]):
    finished = True
    foci_out = list()

    for domfocus in foci: # domfocus is a focus to be subdivided
        seen = set()
        if domfocus[-1] == "2":
            foci_out.append(domfocus)
            continue
        finished = False
        new_foci = list() # list to populate for foci found within domfocus
        for coord in domfocus: # coord is a pixel in the domfocus
            if coord not in seen:
                seen.add((coord))
                if dflist[coord] > threshold: # check if pixel is above threshold
                    focus = list() # focus is new focus being created withing domfocus
                    focus.append((coord)) # add pixel to new focus
                    nearcoords = list() # coords adjacent to coord
                    for count, i in enumerate(coord): # populate nearcoords with adjacent pixels
                        ix = list(coord)
                        ix[count] = i-1
                        if 0 <= ix[count] < lims[count]:
                            ix2 = tuple(ix)
                            if ix2 not in seen:
                                nearcoords.append(ix2)
                        ix[count] = i+1
                        if 0 <= ix[count] < lims[count]:
                            ix2 = tuple(ix)
                            if ix2 not in seen:
                                nearcoords.append(ix2)
                    for near in nearcoords: # explore nearcoords to find all connected pixels above 
                        if near not in seen:
                            seen.add(near)
                            if dflist[near] > threshold: # if near pixel is above threshold
                                focus.append(near) # add near pixel to new focus
                                for count, i in enumerate(near): # add adjacent pixels to nearcoords to continue exploration
                                    ix = list(near)
                                    ix[count] = i-1
                                    if 0 <= ix[count] < lims[count]:
                                        ix2 = tuple(ix)
                                        if ix2 not in seen:
                                            nearcoords.append(ix2)
                                    ix[count] = i+1
                                    if 0 <= ix[count] < lims[count]:
                                        ix2 = tuple(ix)
                                        if ix2 not in seen:
                                            nearcoords.append(ix2)
                    focus_len = len(focus)
                    if focus_len >= min_size: # if this focus is above the size threshold, add it to the new foci list
                        if focus_len < 2*min_size:
                            focus.append("2") # mark focus as not further divisible
                        new_foci.append(focus)
        if len(new_foci) > 1: # if more than one new focus found within domfocus, add them to output
            for new_focus in new_foci:
                foci_out.append(new_focus)
        elif len(new_foci) == 0: # if no foci found, mark the focus for skipping as it will no longer find foci in future thresholds
            domfocus.append("2")
            foci_out.append(domfocus)
        else: # if no new foci found, retain the original domfocus
            foci_out.append(domfocus)

    return(foci_out, finished)
def suboptimisation(dflist, foci, threshold=1000, sensitivity=50, min_size=100):
    seen = set()
    max = int(dflist.max())
    foci_coords = mask_to_coords(foci)
    lims = dflist.shape

    substart = time.time()

    # then do smaller steps to refine optimum
    for i in range(threshold, max, sensitivity):
        # print(i)
        if i not in seen:
            subfoci, finished = subfoci3d(dflist, foci_coords, threshold=i, min_size=min_size, lims=lims)
            foci_coords = subfoci
            # print(len(foci_coords))
            if finished:
                break
    for focus in foci_coords:
        if focus[-1] == "2":
            focus.pop()
    
    foci_mask = coords_to_mask(foci_coords, lims)
    
    return(foci_mask)


########## Emitters and functions for threading ##########
# The emitters call the adding to viewer functions and are activated in the callbacks for the processing functions, which run in the background thread.
# This allows the processing functions to add their results to the viewer without directly modifying the viewer from a background thread, which is not allowed in Qt.
# Create a signal emitter class to communicate between threads when adding mask labels
# Layers have metadata which can be accessed, however this is all accessible globally in the layer_dict
class MaskSignalEmitter(QObject):
    label_ready = Signal(object, str, str, str, str)  # the final mask to add to viewer
# Create a signal emitter class for images too
class ImageSignalEmitter(QObject):
    image_ready = Signal(object, str, str, str)  # the image and its name
# Add labels to viewer - runs in main thread
def add_label_to_viewer(combined_mask, name, labeltype, parent, chan):
    """Add masks as labels to the viewer - runs in main thread."""
    label_layer = viewer.add_labels(combined_mask, name=name)
    label_layer.metadata['type'] = labeltype
    label_layer.metadata['parent'] = parent
    label_layer.metadata['channel'] = chan

    bg_norm_update(event=None)  # Update background normalisation widget
    find_foci_update(event=None)  # Update find foci widget
    split_foci_update(event=None)  # Update split foci widget
    label_layer.contour = 2
# Add images to viewer - runs in main thread
def add_image_to_viewer(image_data, name, image_type, parent):
    """Add image to the viewer - runs in main thread."""
    viewer.add_image(image_data, name=name)
    viewer.layers[name].metadata['type'] = image_type
    viewer.layers[name].metadata['parent'] = parent

########## Viewer utility functions ##########
# Converts list of tuple coordinates from processing functions to a binary array mask for adding to viewer
def coords_to_mask(coords_structure, shape):
    # converts a list of coordinate sets back into a mask image
    mask = np.zeros(shape[-3:], dtype=np.uint16)  # Use uint16 for more IDs
    current_id = 1

    # Iterate through each set of coordinates and assign unique IDs to each focus, this is what a mask is
    for nucleus in coords_structure:
        for z, y, x in nucleus:
            mask[z, y, x] = current_id
        current_id += 1

    return mask
# Extract coordinates from existing label layer into coordinates for processing functions
def mask_to_coords(mask_data):
    """
    Efficiently extract coordinates for each label in a mask using scipy.ndimage.find_objects.
    Returns a list of sets, each containing (z, y, x) tuples for each label.
    """
    
    coords_by_id = []
    is_4d = mask_data.ndim == 4

    # Get bounding boxes for each label
    object_slices = ndimage.find_objects(mask_data)

    for mask_id, slc in enumerate(object_slices, start=1):
        if slc is None:
            continue
        submask = mask_data[slc]
        local_coords = np.where(submask == mask_id)
        # Convert local to global coordinates
        if is_4d:
            # slc: (c, z, y, x) -- skip channel
            global_coords = tuple(local_coords[i] + slc[i+1].start for i in range(3))
            coord_array = np.column_stack(global_coords)
        else:
            # slc: (z, y, x)
            global_coords = tuple(local_coords[i] + slc[i].start for i in range(3))
            coord_array = np.column_stack(global_coords)
        
        coord_list = [tuple(row) for row in coord_array]
        coords_by_id.append(coord_list)

    return coords_by_id



########## Callbacks for processing functions ##########
# Callbacks run in the background which is why we call future.result() to wait for the result of the processing function and then emit the signal to the viewer
# Callback for nucleation
def nucleate_callback(parent, c, name_user):
    """Factory to build a callback for adding nuclei labels."""
    def _callback(future):
        # get the result from the executor
        global layer_dict
        nuclei = future.result()

        # Create an automated name or use the user defined name
        layer_names = list(layer_dict.keys())
        if name_user.strip() == "Auto":
            name_out = 'Nuclei'
        else:
            name_out = name_user
        
        name_ixs = list()
        for layer_name in layer_names:
            if layer_name == name_out:
                name_ixs.append(0)
            elif layer_name.split("[")[0] == name_out:
                name_ixs.append(int(layer_name.split("[")[-1].split("]")[0]))
        if name_ixs:
            name_out += f"[{max(name_ixs)+1}]"  # Append suffix if name already exists
        
        # Create layer object to store metadata and add to layer dict
        global signal_emitter
        signal_emitter.label_ready.emit(nuclei, name_out, "nuclei", parent, str(c))

        layer_dict[name_out] = NucLayer(coords=nuclei, image=parent, channel=c, threshold=None, min_size=None, max_size=None, remove_edges=None)

        find_nuclei_widget.enabled = True  # Re-enable button
        return
    return _callback
# Callback for background normalisation
def background_normalisation_callback(c, parent):
    """Factory to build a callback for background normalisation."""
    def _callback(future):
        new_img = future.result()  # get the result from the executor
        # Emit signal instead of directly adding to viewer
        image_emitter.image_ready.emit(new_img, f"{c} - Normalised", "normalised", parent)
        bg_norm_widget.enabled = True  # Re-enable button
    return _callback
# Callback for find foci
def findfoci3d_callback(emitter, parent, c):
    """Factory to build a callback for adding foci labels."""
    def _callback(future):
        # get the result from the executor
        foci = future.result()
        # add to layer dict with incremented name
        global layer_dict
        mask_count = max([int(name.split("RawFoci")[-1]) for name in layer_dict.keys() if name.startswith('RawFoci')]+[0]) + 1
        layer_dict['RawFoci'+str(mask_count)] = foci
        # create mask to submit to viewer
        emitter.label_ready.emit(foci, 'RawFoci'+str(mask_count), "rawfoci", parent, str(c))
        find_foci_widget.enabled = True  # Re-enable button
        
    return _callback
def subfoci3d_callback(emitter, parent, c):
    """Factory to build a callback for adding foci labels."""
    def _callback(future):
        # get the result from the executor
        foci = future.result()
        # add to layer dict with incremented name
        global layer_dict
        mask_count = max([int(name.split("Foci")[-1]) for name in layer_dict.keys() if name.startswith('Foci')]+[0]) + 1
        layer_dict['Foci'+str(mask_count)] = foci
        # create mask to submit to viewer
        emitter.label_ready.emit(foci, 'Foci'+str(mask_count), "foci", parent, str(c))
        split_foci_widget.enabled = True  # Re-enable button
        
    return _callback





############################ WIDGETS ############################
# Widgets are created with magicgui and call the below widget functions when activated
# The widget functions get the relevant data from the viewer and submit the processing functions to the thread executor
# The result variables are processed in the callbacks, which emit signals to add the results to the viewer using the above functions, and re-enable the buttons for further use
# There are also functions to update the widgets when certain actions are taken such as creating new layers or changing dropdown selections, these functions are connected to the relevant events in the viewer and widgets
# Threadexecutor is used as threads require less overhead than processes due to the lack of data pickling which was the main slow down before
##### Find nuclei #####
@magicgui(call_button="Find nuclei",
          Image={"widget_type": "ComboBox", "choices": []},
          Channel={"widget_type": "ComboBox", "choices": []},
          Threshold={"min": 0, "max": 1000000000, "step": 1, "value": 200},
          Min_size={"label": "Min size", "min": 0, "max": 1000000000, "step": 1, "value": 3000},
          Max_size={"label": "Max size", "min": 0, "max": 1000000000, "step": 1, "value": 1000000},
          name_user={"label": "Name", "widget_type": "LineEdit", "value": "Auto"},
          remove_edges={"label": "Remove Edges", "widget_type": "CheckBox", "value": True}
          )
def find_nuclei_widget(Image: str, Channel: str, Threshold: int = 200, Min_size: int = 3000, Max_size: int = 1000000, remove_edges: bool = True, name_user: str = "Auto"):
    find_nuclei_widget.enabled = False  # Disable button to prevent multiple clicks
    global threadexecutor
    layer = [l for l in viewer.layers if l.name == Image and isinstance(l, napari.layers.Image)][0] # get image layer
    c = int(Channel)  # Extract channel index from string
    # execute function
    future = threadexecutor.submit(nucleate, layer.data[c], threshold=Threshold, min_size=Min_size, max_size=Max_size, remove_edges=remove_edges)
    future.add_done_callback(nucleate_callback(layer.name, c, name_user))
# This function will be called whenever the Image combobox value changes
def find_nuclei_image_change(image_name: str):
    """Updates the Channel combobox based on the selected image."""
    if not image_name:
        return
    
    layer = viewer.layers[image_name]
    
    # Check if the image is multichannel (4D)
    if layer.data.ndim == 4:
        n_channels = layer.data.shape[0]
        find_nuclei_widget.Channel.choices = [i for i in range(n_channels)]
        find_nuclei_widget.Channel.enabled = True
    else:
        # If not 4D, disable channel selection
        find_nuclei_widget.Channel.choices = [0]
        find_nuclei_widget.Channel.enabled = False

    # Update other widget properties based on the selected layer
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())
    
    find_nuclei_widget.Threshold.max = max_val
    find_nuclei_widget.Min_size.max = np.prod(layer.data.shape[-3:])
    find_nuclei_widget.Max_size.max = np.prod(layer.data.shape[-3:])
# Function to update dropdown whenever selection changes
def find_nuclei_update(event):
    img = find_nuclei_widget.Image.value
    if img is None:
        find_nuclei_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
        return
    layer = viewer.layers[img]

    n_channels = layer.data.shape[0]
    find_nuclei_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
    find_nuclei_widget.Channel.choices = [i for i in range(n_channels)]
    
    # Handle both integer and float data types
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())  # Use actual max value for float types
    
    find_nuclei_widget.Threshold.max = max_val
    find_nuclei_widget.Min_size.max = np.prod(layer.data.shape[1:])  # Max size is the total number of pixels
    find_nuclei_widget.Max_size.max = np.prod(layer.data.shape[1:])  # Max size is the total number of pixels

##### Background normalisation #####
@magicgui(call_button="Normalise",
          Image={"widget_type": "ComboBox", "choices": []},
          Channel={"widget_type": "ComboBox", "choices": []},
          Nuclei={"widget_type": "ComboBox", "choices": []},
          Quartile={"min": 0, "max": 1, "step": 0.05, "value": 0.5},
          )
def bg_norm_widget(Image: str, Channel: str, Nuclei: str, Quartile: float = 0.5):
    bg_norm_widget.enabled = False  # Disable button to prevent multiple clicks
    global threadexecutor, layer_dict
    layer = [l for l in viewer.layers if l.name == Image and isinstance(l, napari.layers.Image)][0]
    mask_data = layer_dict[Nuclei].coords # get the actual mask data
    c = int(Channel)  # Extract channel index from string
    # Execute function
    future = threadexecutor.submit(background_normalisation, layer.data[c], mask_data, quartile=Quartile)
    future.add_done_callback(background_normalisation_callback(c, layer.name))
# This function will be called whenever the Image combobox value changes
def bg_norm_image_change(image_name: str):
    """Updates the Channel combobox based on the selected image."""
    if not image_name:
        return
    
    layer = viewer.layers[image_name]
    
    # Check if the image is multichannel (4D)
    if layer.data.ndim == 4:
        n_channels = layer.data.shape[0]
        bg_norm_widget.Channel.choices = [i for i in range(n_channels)]
        bg_norm_widget.Channel.enabled = True
    else:
        # If not 4D, disable channel selection
        bg_norm_widget.Channel.choices = [0]
        bg_norm_widget.Channel.enabled = False

    bg_norm_widget.Nuclei.choices = [l.name for l in viewer.layers if l.metadata.get('type') == 'nuclei' and l.metadata.get('parent') == layer.name]
# Function to update dropdown whenever selection changes
def bg_norm_update(event):
    img = bg_norm_widget.Image.value
    if img is None:
        bg_norm_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
        return
    layer = viewer.layers[img]

    n_channels = layer.data.shape[0]
    bg_norm_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
    bg_norm_widget.Channel.choices = [i for i in range(n_channels)]
    bg_norm_widget.Nuclei.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Labels) and l.metadata.get('type') == 'nuclei']

##### Find foci #####
@magicgui(call_button="Find foci",
          Image={"widget_type": "ComboBox", "choices": []},
          Channel={"widget_type": "ComboBox", "choices": []},
          Nuclei={"widget_type": "ComboBox", "choices": []},
          Threshold={"min": 0, "max": 1000000000, "step": 1, "value": 200},
          Min_size={"min": 0, "max": 1000000000, "step": 1, "value": 50},
          )
def find_foci_widget(Image: str, Channel: str, Nuclei: str, Threshold: int = 200, Min_size: int = 50):
    find_foci_widget.enabled = False  # Disable button to prevent multiple clicks
    global threadexecutor, layer_dict
    layer = [l for l in viewer.layers if l.name == Image and isinstance(l, napari.layers.Image)][0]
    c = int(Channel)  # Extract channel index from string
    if len(layer.data.shape) < 4:
        dflist = layer.data
    else:
        dflist = layer.data[c]  # if 4D select the correct channel
    mask_data = layer_dict[Nuclei].coords  # get the actual mask data
    # Execute function
    future = threadexecutor.submit(findfoci3d, dflist, nuclei=mask_data, threshold=Threshold, min_size=Min_size)
    future.add_done_callback(findfoci3d_callback(signal_emitter, layer.name, c))
    split_foci_widget.Min_size.value = Min_size
    split_foci_widget.Threshold.value = Threshold
    split_foci_widget.Image.value = Image
    split_foci_widget.Channel.value = Channel
# This function will be called whenever the Image combobox value changes
def find_foci_image_change(image_name: str):
    """Updates the Channel combobox based on the selected image."""
    if not image_name:
        return
    
    layer = viewer.layers[image_name]
    # Disable channel selection if the image is a background normalised channel
    if layer.metadata.get('type') == 'normalised':
        find_foci_widget.Channel.value = 0
        find_foci_widget.Channel.enabled = False
        find_foci_widget.Nuclei.choices = [l.name for l in viewer.layers if l.metadata.get('type') == 'nuclei' and l.metadata.get('parent') == layer.metadata.get('parent')]
    # Check if the image is multichannel (4D)
    elif layer.data.ndim == 4:
        n_channels = layer.data.shape[0]
        find_foci_widget.Channel.choices = [i for i in range(n_channels)]
        find_foci_widget.Channel.enabled = True
    else:
        # If not 4D, disable channel selection
        find_foci_widget.Channel.choices = [0]
        find_foci_widget.Channel.enabled = False

    # Update other widget properties based on the selected layer
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())

    find_foci_widget.Threshold.max = max_val
    find_foci_widget.Min_size.max = np.prod(layer.data.shape[-3:])  # Max size is the total number of pixels
# Function to update dropdown whenever selection changes
def find_foci_update(event):
    img = find_foci_widget.Image.value
    if img is None:
        find_foci_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
        return
    layer = viewer.layers[img]

    n_channels = layer.data.shape[0]
    find_foci_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
    find_foci_widget.Channel.choices = [i for i in range(n_channels)]
    find_foci_widget.Nuclei.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Labels) and  l.metadata.get('type') == 'nuclei']
    
    # Handle both integer and float data types
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())  # Use actual max value for float types
    
    find_foci_widget.Threshold.max = max_val
    find_foci_widget.Min_size.max = np.prod(layer.data.shape[1:])  # Max size is the total number of pixels

##### Split foci #####
@magicgui(call_button="Split foci",
          Image={"widget_type": "ComboBox", "choices": []},
          Channel={"widget_type": "ComboBox", "choices": []},
          Foci={"widget_type": "ComboBox", "choices": []},
          Threshold={"min": 0, "max": 1000000000, "step": 1, "value": 200},
          Sensitivity={"min":0, "max":100, "step":1, "value":10},
          Min_size={"min": 0, "max": 1000000000, "step": 1, "value": 50},
          )
def split_foci_widget(Image: str, Channel: str, Foci: str, Threshold: int = 200, Sensitivity: int = 10, Min_size: int = 50):
    split_foci_widget.enabled = False  # Disable button to prevent multiple clicks

    global executor
    layer = [l for l in viewer.layers if l.name == Image and isinstance(l, napari.layers.Image)][0]
    c = int(Channel)  # Extract channel index from string
    if len(layer.data.shape) < 4:
        dflist = layer.data
    else:
        dflist = layer.data[c]  # if 4D select the correct channel

    # Execute function for each focus
    future = executor.submit(suboptimisation, dflist, layer_dict[Foci], threshold=Threshold, min_size=Min_size, sensitivity=Sensitivity)
    future.add_done_callback(subfoci3d_callback(signal_emitter, layer.name, c))
# This function will be called whenever the Image combobox value changes
def split_foci_image_change(image_name: str):
    """Updates the Channel combobox based on the selected image."""
    if not image_name:
        return
    
    layer = viewer.layers[image_name]
    
    # Disable channel selection if the image is a background normalised channel
    if layer.metadata.get('type') == 'normalised':
            split_foci_widget.Channel.value = 0
            split_foci_widget.Channel.enabled = False
            choices = list()
            for l in viewer.layers:
                if l.metadata:
                    if 'foci' in l.metadata.get('type'):
                        if l.metadata.get('parent') == image_name:
                            choices.append(l.name)
            split_foci_widget.Foci.choices = choices
    # Check if the image is multichannel (4D)
    elif layer.data.ndim == 4:
        n_channels = layer.data.shape[0]
        split_foci_widget.Channel.choices = [i for i in range(n_channels)]
        split_foci_widget.Channel.enabled = True
        split_foci_widget.Foci.choices = [l.name for l in viewer.layers if l.metadata.get('type') == 'foci' and l.metadata.get('parent') == layer.name]
    else:
        # If not 4D, disable channel selection
        split_foci_widget.Channel.choices = [0]
        split_foci_widget.Foci.choices = [l.name for l in viewer.layers if l.metadata.get('type') == 'foci' and l.metadata.get('parent') == layer.name]

    # Update other widget properties based on the selected layer
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())

    split_foci_widget.Threshold.max = max_val
    split_foci_widget.Sensitivity.max = max_val
    split_foci_widget.Min_size.max = np.prod(layer.data.shape[1:])  # Max size is the total number of pixels
# Function to update dropdown whenever selection changes
def split_foci_update(event):
    img = split_foci_widget.Image.value
    if img is None:
        split_foci_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
        return
    layer = viewer.layers[img]

    n_channels = layer.data.shape[0]
    split_foci_widget.Image.choices = [l.name for l in viewer.layers if isinstance(l, napari.layers.Image)]
    split_foci_widget.Channel.choices = [i for i in range(n_channels)]

    # Disable channel selection if the image is a background normalised channel
    if layer.metadata.get('type') == 'normalised':
            split_foci_widget.Channel.value = 0
            split_foci_widget.Channel.enabled = False
            choices = list()
            for l in viewer.layers:
                if l.metadata:
                    if 'foci' in l.metadata.get('type'):
                        if l.metadata.get('parent') == split_foci_widget.Image.value:
                            choices.append(l.name)
            split_foci_widget.Foci.choices = choices
    else:
        split_foci_widget.Foci.choices = [l.name for l in viewer.layers if l.metadata.get('type') == 'foci' and l.metadata.get('parent') == layer.name]
    # Handle both integer and float data types
    if np.issubdtype(layer.data.dtype, np.integer):
        max_val = np.iinfo(layer.data.dtype).max
    else:
        max_val = int(layer.data.max())  # Use actual max value for float types

    split_foci_widget.Threshold.max = max_val
    split_foci_widget.Sensitivity.max = max_val
    split_foci_widget.Min_size.max = np.prod(layer.data.shape[1:])  # Max size is the total number of pixels





############################ RUN ############################
if __name__ == "__main__":
    from qtpy.QtWidgets import QWidget, QVBoxLayout, QLabel, QFrame, QScrollArea
    from qtpy.QtCore import Qt

    # Create a ProcessPoolExecutor
    cpus = cpu_count()
    if cpus <= 4:
        executor = ProcessPoolExecutor(max_workers=cpus)
        threadexecutor = ThreadPoolExecutor(max_workers=cpus)
    else:
        executor = ProcessPoolExecutor(max_workers=cpu_count()-4)
        threadexecutor = ThreadPoolExecutor(max_workers=cpu_count()-4)

    # Run napari
    viewer = napari.Viewer()

    # Create signal emitters and connect signals
    signal_emitter = MaskSignalEmitter()
    signal_emitter.label_ready.connect(add_label_to_viewer)
    image_emitter = ImageSignalEmitter()
    image_emitter.image_ready.connect(add_image_to_viewer)

    # Create a container widget for better layout
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setSpacing(10)

    # Helper function to create section headers and dividers
    def create_section_header(text):
        label = QLabel(text)
        label.setAlignment(Qt.AlignCenter)
        label.setStyleSheet("font-weight: bold; color: #444; padding: 5px;")
        return label
    def create_divider():
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setFrameShadow(QFrame.Sunken)
        line.setStyleSheet("color: #ccc;")
        return line

    # Add widgets with headers and dividers
    layout.addWidget(create_section_header("FIND NUCLEI"))
    layout.addWidget(find_nuclei_widget.native)
    layout.addWidget(create_divider())
    layout.addWidget(create_section_header("BACKGROUND NORMALISATION"))
    layout.addWidget(bg_norm_widget.native)    
    layout.addWidget(create_divider())
    layout.addWidget(create_section_header("FIND FOCI"))
    layout.addWidget(find_foci_widget.native)
    layout.addWidget(create_divider())
    layout.addWidget(create_section_header("SPLIT FOCI"))
    layout.addWidget(split_foci_widget.native)

    # Add stretch to push widgets to the top
    layout.addStretch()

    # Add a scroll area for the container
    scroll_area = QScrollArea()
    scroll_area.setWidgetResizable(True)
    scroll_area.setWidget(container)
    scroll_area.setMinimumHeight(200)

    # Update the "Channel" combobox when the Image combobox value changes
    find_nuclei_widget.Image.changed.connect(find_nuclei_image_change)
    bg_norm_widget.Image.changed.connect(bg_norm_image_change)
    find_foci_widget.Image.changed.connect(find_foci_image_change)
    split_foci_widget.Image.changed.connect(split_foci_image_change)

    # Connect events for all widgets
    viewer.layers.events.inserted.connect(find_nuclei_update)
    viewer.layers.events.inserted.connect(bg_norm_update)
    viewer.layers.events.inserted.connect(find_foci_update)
    viewer.layers.events.inserted.connect(split_foci_update)
    # can remove after testing
    viewer.layers.selection.events.active.connect(find_nuclei_update)
    viewer.layers.selection.events.active.connect(bg_norm_update)
    viewer.layers.selection.events.active.connect(find_foci_update)
    viewer.layers.selection.events.active.connect(split_foci_update)

    viewer.window.add_dock_widget(scroll_area, area='right', name="Analysis Tools")

    # layer1 = viewer.open("Q:/if/immersa/ko_n1_4h_6.tiff") # loading test image 

    # Run
    napari.run()



















