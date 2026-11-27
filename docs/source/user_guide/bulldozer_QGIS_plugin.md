# Bulldozer QGIS Plugin

In addition to the [Command-Line Interface (CLI)](bulldozer_cli.md) and [Python API](bulldozer_python_api.md), **Bulldozer** includes a dedicated [QGIS plugin](https://github.com/CNES/bulldozer-qgis-plugin). The **Bulldozer QGIS plugin** provides a graphical interface to use **Bulldozer** directly from [QGIS](https://qgis.org/).

The plugin allows users to:

* Run the standard DTM extraction pipeline directly from QGIS.
* Configure advanced processing parameters directly from the interface.
* Generate a configuration file for reproducible workflows.
* Run the pipeline using a configuration file instead of specifying each input parameter manually.


## Table of contents

* [Installation](#installation)
* [Getting started](#getting-started)
* [Advanced usage](#advanced-usage)
* [Output products](#output-products)
* [License](#license)

---

## Installation

### Prerequisites

- QGIS 3.0 or higher.

<!--
> **TODO:** Add this section when the plugin is accepted on QGIS

 ### From the QGIS Plugin Manager

1. Open QGIS.
2. Open **Plugins → Manage and Install Plugins**.
3. Search for **BulldozerDtmProvider**.
4. Select the plugin.
5. Click **Install Plugin**. -->

### Manual installation

You can also install the plugin manually.

1. **Download:** Download the latest version of the plugin from the [GitHub repository](https://github.com/CNES/bulldozer-qgis-plugin).
2. **Install:** Copy the plugin files into your QGIS plugin directory, typically located at:
    - Linux: `~/.local/share/QGIS/QGIS3/profiles/default/python/plugins/`
    - Windows: `C:\Users\[username]\AppData\Roaming\QGIS\QGIS3\profiles\default\python\plugins\`
3. **Restart QGIS:** Restart QGIS to load the plugin.
4. **Enable the plugin:** Open **Plugins → Manage and Install Plugins**, select **Bulldozer**, and make sure the plugin is enabled.

---

## Getting started

This section provides a minimal example of how to run **Bulldozer** from QGIS. For advanced usage, please refer to the [corresponding section](#advanced-usage).

1. **Activate the plugin *(if necessary)*:** Open **Plugins → Manage and Install Plugins**, select **Bulldozer** from the list of installed plugins, and make sure that the checkbox is enabled.

2. **Open the Processing Toolbox *(if necessary)*:** Open **View → Panels** and enable **Processing Toolbox** if it is not already visible. You should then see the **Bulldozer** logo in the Processing Toolbox, as shown below:

   <div align="left">
       <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_in_processing_toolbar.png" width="512">
   </div>

3. **Open the standard Bulldozer processing algorithm:** Click on the first item in the list, corresponding to the standard **Bulldozer** processing algorithm:

   <div align="left">
       <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_standard_plugin.png" width="512">
   </div>

4. **Configure the required parameters:**

   * **Select your DSM:** Select one of the layers already loaded in your current QGIS project, or click the **`...`** button on the right-hand side of the field and select your input TIFF format DSM file.

   * **Choose your output directory:** Click **`...` → `Save to Directory...`** and select an existing output directory. You can also create a new directory by entering its name.

5. **Run Bulldozer:** Click the **Run** button. The progress bar should advance until the process is complete. Once the process has finished, the output DTM will be automatically added to the active layers of the QGIS project, and the plugin interface should look as follows:

   <div align="left">
       <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_standard_plugin_process_ended.png" width="512">
   </div>

---

## Advanced usage

This section describes the advanced features available in the **Bulldozer QGIS plugin**.

### Using advanced parameters in the standard plugin

In addition to the required parameters (`input_dsm` and `output_directory`), you can access all available **Bulldozer** options by expanding the **Advanced Parameters** section using the arrow on the left.

This gives you access to the full set of **Bulldozer** parameters described in the dedicated [Bulldozer parameters](bulldozer_options.md) documentation.

The plugin interface should look as follows:

<div align="left">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_standard_plugin_options.png" width="512">
</div>

None of these additional options are required. Once you have configured your **Bulldozer** parameters, click the **Run** button to start the process.

As in the standard workflow, once processing is complete, the output DTM is automatically added to the active layers of the QGIS project.

### Generating a configuration file

To reproduce a **Bulldozer** processing run, you can either reuse the configuration file generated during a previous execution or create a new configuration file directly from the QGIS plugin.

After a processing run, the configuration file used by **Bulldozer** can be found at: `output_dir/logs/used_conf.yaml`.

Alternatively, you can generate a configuration file without running the entire processing pipeline by using the second algorithm in the plugin list: **Bulldozer (generate config file)**.

To generate a configuration file:

1. **Configure the Bulldozer parameters:** As described in the [previous section](#using-advanced-parameters-in-the-standard-plugin), configure the required parameters and add any optional parameters you want to include in the configuration file.

2. **Choose the output file:** Click **`...` → `Save to File...`** and specify the path and filename of the YAML configuration file to generate.

   The plugin interface should look as follows:

   <div align="left">
       <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_generate_config_file_plugin.png" width="512">
   </div>

3. **Generate the configuration file:** Click the **Run** button. The configuration file is then generated at the location specified in the previous step.

This algorithm is particularly useful when you want to share a **Bulldozer** configuration with other users or store a configuration for reproducible processing workflows.

### Using a configuration file

Instead of entering the **Bulldozer** parameters manually, you can provide an existing configuration file directly.

To do so, select the third algorithm in the plugin list: **Bulldozer (Using config file)**.

Click **`...`** and select a valid **Bulldozer** YAML configuration file, as illustrated below:

<div align="left">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/bulldozer_qgis_plugin/bulldozer_using_config_file_plugin.png" width="512">
</div>

Once the configuration file has been selected, click the **Run** button to start the processing. **Bulldozer** will use the parameters defined in the configuration file to generate the output DTM.

The output DTM will be automatically added to the active layers of the QGIS project once processing is complete.

---

## Output products

After execution, the plugin automatically adds the output DTM as a layer to the current QGIS project. You can also find all other **Bulldozer** outputs in the output directory specified in the `output_dir` field.

For a detailed description of each output, refer to the [**Bulldozer** outputs](bulldozer_outputs.md) documentation.

---

## License

The plugin is licensed under the [GPL-2.0](https://opensource.org/license/gpl-2.0) license, as required by QGIS.

