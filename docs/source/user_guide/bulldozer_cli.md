# Bulldozer Command-Line Interface (CLI)

**Bulldozer** provides a command-line interface (CLI) to extract a Digital Terrain Model (DTM) from a Digital Surface Model (DSM).

The CLI can be used in two main ways:

- [Using a configuration file](#usage-with-a-configuration-file)
- [Passing parameters directly via command-line arguments](#usage-with-command-line-parameters)

---

## General help

To display the short help message:
```sh
bulldozer --help
```

To display extended help:
```sh
bulldozer --long_usage
```

To display expert parameters:
```sh
bulldozer --expert_mode
```

To show the installed version:
```sh
bulldozer --version
```

---

## Usage with a configuration file

```sh
bulldozer config.yaml
```

This mode allows you to define all parameters in a configuration file.

If additional CLI arguments are provided, they override the values defined in the configuration file.

!!! info
    Configuration templates are available in the `conf` directory. You may also create your own configuration files, provided that they include at least the two mandatory parameters: `dsm_path` and `output_dir`.

The available optional parameters correspond to the long-form command-line options (`--<parameter>`) listed in the section [usage with command line parameters](#usage-with-command-line-parameters). For a detailed description of their behavior, please refer to the page: [**Bulldozer** parameters](bulldozer_options.md).

!!! info
    This mode is recommended for: reproducible workflows, large-scale production processing, batch execution on HPC systems.

---

## Usage with command-line parameters

### Minimal example

```sh
bulldozer -dsm input_dsm.tif -out output_directory
```

### Required arguments

| Argument               | Description                      |
|------------------------|----------------------------------|
| `-dsm`, `--dsm_path`   | Input DSM path.                  |
| `-out`, `--output_dir` | Output directory path.           |

---

### Optional parameters (standard mode)

| Argument                                              | Description                                        |
|-------------------------------------------------------|----------------------------------------------------|
| `-ndsm`, `--generate_ndsm`                            | Generate the Normalized Digital Surface Model (nDSM=DSM-DTM). |
| `-contour`, `--generate_contour_map`                  | Generate the contour map of the Digital Terrain Model in output. |
| `-interval <value>`, `--contour_interval <value>`     | Contour elevation interval (in meter).             |
| `-max_size <value>`, `--max_object_size <value>`      | Foreground max object size (in meter).             |
| `-ground <mask.tif>`, `--ground_mask_path <mask.tif>` | Path to the binary ground classification mask.     |
| `-anchors`, `--activate_ground_anchors`               | Activate ground anchor detection (ground pre-detection). |
| `-workers <value>`, `--nb_max_workers <value>`        | Max number of CPU core to use.                     |
| `-dev`, `--developer_mode`                            | To keep the intermediate results.                  |

---

### Expert parameters

These optional parameters control internal algorithm behaviour and should be modified only by advanced users.

| Argument                                              | Description                                                                           |
|-------------------------------------------------------|---------------------------------------------------------------------------------------|
| `-reg_it <value>`, `--reg_filtering_iter <value>`     | Number of regular mask filtering iterations.                                          |
| `-skip_p`, `--skip_preview`                           | Skip the PNG preview rendering step.                                                  |
| `-dsm_z <value>`, `--dsm_z_accuracy <value>`          | Altimetric height accuracy of the input DSM (m). If null, use the default value: 2*planimetric resolution. |
| `-max_slope <value>`, `--max_ground_slope <value>`    | Maximum slope of the observed landscape terrain (%).                                  |
| `-unhook_it <value>`, `--prevent_unhook_iter <value>` | Number of unhook iterations.                                                          |
| `-outer <value>`, `--num_outer_iter <value>`          | Number of gravity step iterations.                                                    |
| `-inner <value>`, `--num_inner_iter <value>`          | Number of tension iterations.                                                         |
| `-context <value>`, `--mp_context <value>`            | To use a multiprocessing context among those available : `spawn`, `fork`, or `forkserver`. |
| `-inter_write`, `--intermediate_write`                | To write intermediate results instead of keeping all in memory.                       |
| `-below_dsm`, `--enforce_dtm_below_dsm`               | Ensure that DTM <= DSM even in noisy areas.                                           |

### Command with options example

```sh
bulldozer -dsm input_dsm.tif -out results -ndsm -workers 8 -max_size 32
```

---

## Output products

The results products are listed in the [**Bulldozer** outputs](bulldozer_outputs.md) page.

---

## Performance considerations

- Use `-workers` to control CPU usage.
- On HPC systems, ensure allocated CPU cores match the `-workers` value.
