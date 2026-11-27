# Bulldozer Python API

In addition to the command-line interface, **Bulldozer** provides a Python API to extract a Digital Terrain Model (DTM) from a Digital Surface Model (DSM).  

The main entry point of the API is:
```python
from bulldozer import dsm_to_dtm
```


You can use it either with a [configuration file](#usage-with-a-configuration-file) or with [direct parameters](#usage-with-direct-parameters).  

The API is recommended for:

- Integration into scientific workflows
- Jupyter notebook usage
- Automated pipelines
- Custom processing chains

---

## Usage with a configuration file

```python
from bulldozer import dsm_to_dtm

dsm_to_dtm(config_path="conf.yaml")
```

This mode provides:

- Full reproducibility
- Cleaner experiment tracking
- Easier parameter tuning

!!! info
    If additional keyword arguments are provided, they override the values defined in the configuration file.

---

## Usage with direct parameters

```python
from bulldozer import dsm_to_dtm

dsm_to_dtm(
    dsm_path="input_dsm.tif",
    output_dir="output_dir"
)
```

### Required parameters

| Parameter    | Description                              | Type    | Default value | Required | 
|--------------|------------------------------------------|---------|---------------|----------|
| `dsm_path`   | Input DSM path.                          | str     | None          | Yes      |
| `output_dir` | Output directory path.                   | str     | None          | Yes      |

---

### Optional parameters

All parameters available in the CLI are also available in the Python API as keyword arguments.

| Argument                  | Description                                                     | Type    | Default value | Required |
|---------------------------|-----------------------------------------------------------------|---------|---------------|----------|
| `generate_ndsm`           | Generate the Normalized Digital Surface Model (nDSM=DSM-DTM).   | bool    | False         | No       |
| `generate_contour_map`    | Generate the contour map of the Digital Terrain Model in output. | bool    | False         | No       |
| `contour_interval`        | Contour elevation interval (in meter).                          | float   | 10.0          | No       |
| `max_object_size`         | Foreground max object size (in meter).                          | float   | 16            | No       |
| `ground_mask_path`        | Path to the binary ground classification mask.                  | str     | None          | No       |
| `activate_ground_anchors` | Activate ground anchor detection (ground pre-detection).        | bool    | False         | No       |
| `nb_max_workers`          | Max number of CPU core to use.                                  | int     | None (\*)     | No       |
| `developer_mode`          | To keep the intermediate results.                               | bool    | False         | No       |
(\*) if None, use maximum number of available CPU core. 

---

### Expert parameters

!!! warning
    These parameters control internal algorithm behaviour and should be modified only by advanced users.

| Argument              | Description                                                                               | Type    | Default value | Required |
|-----------------------|-------------------------------------------------------------------------------------------|---------|---------------|----------|
| `reg_filtering_iter`  | Number of regular mask filtering iterations.                                              | int     | None (*)      | No       |
| `skip_preview`        | Skip the PNG preview rendering step.                                                      | bool    | False         | No       |
| `dsm_z_accuracy`      | Altimetric height accuracy of the input DSM (m). If null, use the default value: 2*planimetric resolution. | float   | None (**)     | No       |
| `max_ground_slope`    | Maximum slope of the observed landscape terrain (%).                                      | float   | 20.0          | No       |
| `prevent_unhook_iter` | Number of unhook iterations.                                                              | int     | 10            | No       |
| `num_outer_iter`      | Number of gravity step iterations.                                                        | int     | 25            | No       | 
| `num_inner_iter`      | Number of tension iterations.                                                             | int     | 5             | No       | 
| `mp_context`          | To use a multiprocessing context among those available : `spawn`, `fork`, or `forkserver`. | str     | "fork"        | No       |
| `intermediate_write`  | To write intermediate results instead of keeping all in memory.                           | bool    | False         | No       |
| `enforce_dtm_below_dsm` | Ensure that DTM <= DSM even in noisy areas.                                             | bool    | False         | No       |

(\*) if None, use the default value: `int(max_object_size / 4)`.  
(\*\*) if None, use the default value: `2 * planimetric_resolution`.

---

### Example of Python usage with options

```python
from bulldozer import dsm_to_dtm

# Run Bulldozer processing
dsm_to_dtm(
    dsm_path="input_dsm.tif",
    output_dir="results/",
    generate_ndsm=True,
    max_object_size=32,
    nb_max_workers=8
)
```

---

## Output products

The function does not return the DTM as a NumPy array.  
It writes results directly to disk for scalability and memory efficiency.  
The results products are listed in the [**Bulldozer** outputs](bulldozer_outputs.md) page.

---

## Performance considerations

- Use `nb_max_workers` to control CPU usage.
- On HPC systems, ensure allocated CPU cores match the `nb_max_workers` value.

