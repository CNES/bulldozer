# Bulldozer options

This page provides a comprehensive reference of all available parameters in **Bulldozer**.  
These options allow users to control the behavior of the processing pipeline, adapt the tool to different types of input data, and fine-tune the resulting Digital Terrain Model. Most applications only require adjusting the standard options, while expert options provide finer control over the internal filtering and optimization processes.

---

## Quick Navigation

### Options
- [generate_ndsm](#generate_ndsm)
- [generate_contour_map](#generate_contour_map)
- [contour_interval](#contour_interval)
- [max_object_size](#max_object_size)
- [ground_mask_path](#ground_mask_path)
- [activate_ground_anchors](#activate_ground_anchors)
- [nb_max_workers](#nb_max_workers)
- [developer_mode](#developer_mode)

### Expert Options
- [reg_filtering_iter](#reg_filtering_iter)
- [skip_preview](#skip_preview)
- [dsm_z_accuracy](#dsm_z_accuracy)
- [max_ground_slope](#max_ground_slope)
- [prevent_unhook_iter](#prevent_unhook_iter)
- [num_outer_iter](#num_outer_iter)
- [num_inner_iter](#num_inner_iter)
- [mp_context](#mp_context)
- [intermediate_write](#intermediate_write)
- [enforce_dtm_below_dsm](#enforce_dtm_below_dsm)

---

## Parameter Specifications

The following tables provide an overview of the available **Bulldozer** parameters, including their descriptions, data types, default values, and units.

=== "Options"

    | Name | Description | Type | Default value | Unit |
    |---|---|---|---|---|
    | `generate_ndsm` | Generate a normalized Digital Surface Model (nDSM). | `bool` | `False` | — |
    | `generate_contour_map` | Generate a contour map from the resulting DTM. | `bool` | `False` | — |
    | `contour_interval` | Vertical spacing between consecutive contour lines. | `float` | `10.0` | m |
    | `max_object_size` | Maximum characteristic size of foreground objects. | `float` | `16.0` | m |
    | `ground_mask_path` | Path to the binary ground classification mask. | `str` or `None` | `None` | — |
    | `activate_ground_anchors` | Enable automatic ground anchor detection. | `bool` | `False` | — |
    | `nb_max_workers` | Maximum number of CPU core to use. | `int` or `None` | `None` | workers |
    | `developer_mode` | Preserve additional intermediate processing results for debugging. | `bool` | `False` | — |

=== "Expert options"

    | Name | Description | Type | Default value | Unit |
    |---|---|---|---|---|
    | `reg_filtering_iter` | Number of regular mask filtering iterations. | `int` or `None` | `None` | iterations |
    | `skip_preview` | Skip generation of the DTM PNG preview. | `bool` | `False` | — |
    | `dsm_z_accuracy` | Estimated vertical accuracy of the input DSM. | `float` or `None` | `None` (automatic) | meters |
    | `max_ground_slope` | Maximum expected terrain slope. | `float` | `20.0` | % |
    | `prevent_unhook_iter` | Number of iterations preventing terrain detachment from reliable ground locations. | `int` | `10` | iterations |
    | `num_outer_iter` | Number of gravity step iterations. | `int` | `25` | iterations |
    | `num_inner_iter` | Number of inner tension optimization iterations. | `int` | `5` | iterations |
    | `mp_context` | Multiprocessing context (`spawn`, `fork` or `forkserver`). | `str` | `"fork"` | — |
    | `intermediate_write` | Write intermediate processing products to disk. | `bool` | `False` | — |
    | `enforce_dtm_below_dsm` | Enforce that DTM <= DSM even in noisy areas. | `bool` | `False` | — |


## Options

### generate_ndsm

Generate a normalized Digital Surface Model (nDSM), also referred to as a Digital Height Model (DHM).
The nDSM is computed as the difference between the input DSM and the generated DTM:
`nDSM = DSM - DTM`

It therefore represents the height of above-ground objects relative to the estimated terrain surface. Buildings, vegetation, and other elevated objects typically appear with positive height values, while ground pixels are expected to have values close to zero.

Enable this option when object heights are required in addition to the DTM.


#### Example
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/tutorials/tutorial_LiDAR_result_DHM_Nice.png" alt="nDSM" width="400"/>
<br>
<em>nDSM generated</em>
</div>

---

### generate_contour_map

Generate a contour map from the Digital Terrain Model (DTM) produced by **Bulldozer**.

When enabled, this option generates contour lines connecting points of equal elevation on the reconstructed terrain surface. These lines provide a simplified representation of the terrain topography, making it easier to visualize elevation variations, slopes, ridges, and valleys.

Contour maps are particularly useful for terrain analysis, cartographic visualization, and GIS applications.

The spacing between contour lines is controlled by the `contour_interval` parameter.

#### Example
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/contour_map_10.png" alt="Contour Map" width="400"/>
<br>
<em>Contour map generated</em>
</div>

---

### contour_interval

Elevation interval between consecutive contour lines, expressed in meters.

This parameter controls the vertical spacing of the contour lines generated when `generate_contour_map` is enabled.

A smaller interval produces more contour lines, providing a more detailed representation of terrain variations. However, it may also result in a visually dense map, particularly in steep or irregular terrain.

Conversely, a larger interval produces fewer contour lines, offering a simpler and more readable representation of the overall terrain morphology, but with less elevation detail.

The appropriate interval depends on the terrain characteristics, the resolution and vertical accuracy of the input data, and the intended application.

For example, a `contour_interval` of 5 meters generates contour lines at elevations separated by 5 meters (e.g., 100 m, 105 m, 110 m).

#### Examples
- **Example 1:** 
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/contour_map_5.png" alt="Contour Map 5" width="400"/>
<br>
<em>Contour map generated with contour_interval = 5</em>
</div>

- **Example 2:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/contour_map_10.png" alt="Contour Map 10" width="400"/>
<br>
<em>Contour map generated with contour_interval = 10</em>
</div>

- **Example 3:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/contour_map_50.png" alt="Contour Map 50" width="400"/>
<br>
<em>Contour map generated with contour_interval = 50</em>
</div>

---

### max_object_size

Maximum characteristic size of foreground objects, expressed in meters.

This parameter controls the spatial scale used by **Bulldozer** to distinguish terrain from above-ground objects such as buildings or vegetation. It should generally be chosen according to the size of the largest objects that need to be removed from the DSM during DTM extraction.

Increasing `max_object_size` allows larger objects to be considered as foreground and removed from the terrain model. However, using a value that is unnecessarily large may also affect the reconstruction of genuine terrain features.
Conversely, a value that is too small may cause large objects to remain partially visible in the resulting DTM.

If you provide a value that is not a power of two, **Bulldozer** will use the closest power-of-two value.


#### Examples
- **Example 1:** 
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_max_obj_size_8.PNG" alt="max object size 8" width="400"/>
<br>
<em>DTM generated with max_object_size = 8</em>
</div>

- **Example 2:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_max_obj_size_16.PNG" alt="max object size 16" width="400"/>
<br>
<em>DTM generated with max_object_size = 16</em>
</div>

- **Example 3:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_max_obj_size_32.PNG" alt="max object size 32" width="400"/>
<br>
<em>DTM generated with max_object_size = 32</em>
</div>

---

### ground_mask_path

Path to a binary mask identifying pixels known to belong to the ground.

The ground mask provides **Bulldozer** with prior information about reliable ground locations. These pixels can be used to guide the terrain reconstruction and constrain the DTM in areas where distinguishing ground from foreground objects would otherwise be difficult.
This can be particularly useful in complex scenes containing dense buildings, vegetation, steep terrain, or large objects.

The mask must be spatially consistent with the input DSM. Pixels identified as ground should correspond to locations where the DSM elevation can reliably be considered representative of the terrain.
Providing an accurate ground mask can improve DTM reconstruction, while an incorrect or overly restrictive mask may introduce unwanted constraints.

#### Example
- Example of ground mask
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/ground_mask.PNG" alt="ground mask" width="400"/>
<br>
<em>Ground Mask</em>
</div>

- Dtm without ground mask
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_without_ground_mask.PNG" alt="DTM without ground mask" width="400"/>
<br>
<em>DTM generated without ground mask</em>
</div>

- Dtm with ground mask
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_with_ground_mask.PNG" alt="DTM with ground mask" width="400"/>
<br>
<em>DTM generated with ground mask</em>
</div>

---

### activate_ground_anchors

Enable the automatic detection and use of ground anchors during DTM extraction.

Ground anchors are locations considered sufficiently reliable to constrain the estimated terrain surface. They help prevent the reconstructed DTM from drifting away from elevations that are likely to correspond to the actual ground.

Enabling this option can improve terrain preservation, particularly in scenes where large foreground objects or complex topography make ground estimation more difficult.
Disabling ground anchors gives the filtering process more freedom but may result in a less constrained terrain reconstruction in ambiguous areas.

#### Examples
- **Example 1:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_ground_anchors.PNG" alt="DTM with ground anchors" width="400"/>
<br>
<em>DTM generated with activate_ground_anchors = True</em>
</div>

- **Example 2:**
<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_options/dtm_max_obj_size_16.PNG" alt="DTM without ground anchors" width="400"/>
<br>
<em>DTM generated with activate_ground_anchors = False</em>
</div>


---

### nb_max_workers

Maximum number of CPU workers that **Bulldozer** is allowed to use for parallel processing.

Increasing this value can reduce processing time on machines with multiple CPU cores, especially for large DSMs. The effective performance gain depends on the dataset, the processing stage, and the available hardware resources.
A lower value limits CPU usage and may be preferable when **Bulldozer** is executed alongside other applications or when system resources need to remain available.

This parameter affects computational performance only and is not expected to modify the resulting DTM.

---

### developer_mode

Enable developer-oriented outputs and preserve additional intermediate processing results.

When activated, **Bulldozer** keeps information and products generated during the different stages of the processing pipeline. These intermediate results can be useful for debugging, understanding the behavior of the algorithm, or investigating unexpected DTM results.
This option is primarily intended for debugging and diagnostic purposes. 

It may increase disk usage and should generally remain disabled for standard production runs.


---

## Expert options

!!! warning
    These parameters directly affect the internal filtering and optimization behavior of **Bulldozer**. They are intended for advanced users who need to fine-tune the algorithm for specific datasets or acquisition conditions. For most applications, keeping the default values is recommended.

---

### reg_filtering_iter

Number of iterations applied during regular mask filtering.

Regular filtering is used to stabilize the classification and reduce small isolated or inconsistent regions in the mask. Increasing the number of iterations generally produces a more spatially regular classification, but may also progressively remove small terrain details or modify narrow structures.
This parameter should therefore only be adjusted when the default mask regularization is insufficient for the characteristics of the input data.

---

### skip_preview

Skip the PNG preview rendering step.

When enabled, this option disables the generation of the PNG preview image of the resulting Digital Terrain Model (DTM). This preview provides a quick visual overview of the reconstructed terrain surface without requiring specialized GIS software.
Skipping preview generation can reduce processing time and disk usage, particularly when working with large datasets or running multiple processing jobs.
This option does not affect the computation or quality of the generated DTM or other output products. It only controls the creation of the DTM preview image.  
By default, `skip_preview` is set to `False`, meaning that the PNG preview of the DTM is generated automatically.

---

### dsm_z_accuracy

Estimated vertical (altimetric) accuracy of the input DSM, expressed in meters.

This parameter represents the expected uncertainty of DSM elevation values and allows **Bulldozer** to account for measurement noise when distinguishing meaningful elevation differences from variations caused by data uncertainty.  
A higher value indicates a noisier or less vertically accurate DSM, while a lower value indicates more precise elevation measurements.

The value should ideally reflect the characteristics of the sensor, reconstruction method, or DSM production process used to generate the input data. By default, `dsm_z_accuracy` is automatically set to twice the planimetric resolution of the input DSM. For example, for a Pléiades DSM with a 50 cm resolution, the default value is set to 1 m.

---

### max_ground_slope

Maximum expected terrain slope (%).

This parameter helps **Bulldozer** distinguish steep but valid terrain from abrupt elevation changes associated with foreground objects.

Increasing the value allows steeper surfaces to be interpreted as terrain, which can be necessary in mountainous or strongly rugged terrain. Conversely, a lower value imposes a stronger assumption of relatively smooth terrain.  
An unsuitable value may cause steep terrain to be interpreted as foreground, or object boundaries to be incorrectly incorporated into the DTM.

---

### prevent_unhook_iter

Number of iterations during which the terrain surface is prevented from becoming detached from reliable ground locations.

This parameter controls an internal stabilization mechanism used during the iterative DTM reconstruction. Its purpose is to maintain a connection between the evolving terrain surface and elevations considered representative of the ground, especially during the early stages of the optimization.

Increasing this value strengthens this constraint for a longer portion of the reconstruction process. In most cases, the default value provides an appropriate balance and should only be modified for advanced tuning.

---

### num_outer_iter

Number of outer optimization iterations, corresponding to the main gravity-driven evolution of the terrain surface.

During these iterations, the estimated terrain surface progressively evolves toward the ground while foreground objects are excluded from the reconstruction.
Increasing the number of outer iterations gives the algorithm more opportunities to converge toward a stable terrain estimate, but also increases processing time. Beyond a certain point, additional iterations may provide little or no improvement.

This parameter primarily controls the global progression of the iterative DTM reconstruction.

---

### num_inner_iter

Number of inner optimization iterations performed for each outer iteration.

These iterations control the internal relaxation or tension of the estimated terrain surface. They allow the surface to progressively adjust and regularize before the next outer iteration is performed.  
Increasing this value can lead to a more fully relaxed surface at each stage of the optimization, at the cost of additional computation time.

Together, `num_inner_iter` and `num_outer_iter` parameters determine the overall computational effort devoted to iterative optimization.

---

### mp_context

Multiprocessing context used to create and manage worker processes.

This option controls the process-starting strategy used by Python multiprocessing.
Changing this parameter can be useful when integrating **Bulldozer** into specific applications, containers, notebooks, or multiprocessing environments.  
It does not directly affect DTM extraction results and should normally be left at its default value unless multiprocessing compatibility issues are encountered.

---

### intermediate_write

Write intermediate processing products to disk during execution.

When enabled, intermediate results generated by the different processing stages are saved rather than being kept only for the duration of the computation.  
This option can be useful for debugging, inspecting the evolution of the ground classification and terrain reconstruction, or analyzing a particular stage of the pipeline.

Writing intermediate products may significantly increase disk usage and I/O operations, especially for large datasets. It is therefore generally unnecessary for standard processing.

---

### enforce_dtm_below_dsm

Enforce the physical constraint that the generated DTM remains below or equal to the input DSM even in noisy areas.

For a consistent DSM, the terrain elevation is generally expected to be lower than or equal to the corresponding surface elevation (`DTM <= DSM`). However, noise, interpolation effects, or local inconsistencies in the input DSM may occasionally cause the estimated terrain surface to exceed the DSM.
When this option is enabled, **Bulldozer** explicitly enforces this constraint, including in noisy or locally inconsistent areas.  
This can help produce physically consistent outputs, although the effect should be considered in relation to the vertical accuracy and noise characteristics of the input DSM.