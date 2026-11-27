# Bulldozer, a DTM extraction tool requiring only a DSM as input

<div align="center">
<img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/result_overview.gif" alt="demo" width="400"/>
</div>

---

**Bulldozer** is a free scalable open source Digital Terrain Model (DTM) extraction tool developed at [CNES](https://cnes.fr/en/).  
This software supports both noisy satellite Digital Surface Models (DSM) and high-quality Lidar DSM.  

**Bulldozer** is currently under active development and integrated into various projects & missions:

<div align="center">
<p align="center">
  <a href="https://co3d.cnes.fr/en/co3d-0" target="_blank">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/associated_projects/logo-CO3D-cnes.png"
         alt="CO3D project" height="70">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.spaceclimateobservatory.org/scoast-dt" target="_blank">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/associated_projects/logo-SCO.png"
         alt="Space Climate Observatory" height="65">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.ai4geo.eu" target="_blank">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/associated_projects/logo-AI4GEO.png"
         alt="AI4GEO project" height="75">
  </a>
  &nbsp;&nbsp;&nbsp;&nbsp;
  <a href="https://www.evo-land.eu" target="_blank">
    <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/associated_projects/logo-evoland.png"
         alt="Evoland project" height="60">
  </a>
</p>
</div>

## Key Features

- Digital Terrain Model (DTM) extraction from a single Digital Surface Model (DSM)
- Requires only a DSM as mandatory input
- Optional ground / non-ground mask support
- Designed for both noisy satellite DSMs and high-quality LiDAR DSMs
- Command-line interface (CLI)
- Python API
- Configuration-file based execution
- QGIS Plugin
- Docker container support
- Fully open-source (Apache 2.0)

## Documentation structure

### Getting Started

- [Installation](source/getting_started/installation.md)
- [Quick start](source/getting_started/quick_start.md)

### User guide
 
- [Run Bulldozer](source/user_guide/how_to_run_bulldozer.md) 
  - [Prerequisite](source/user_guide/input_data_preprocessing.md)
  - [Using CLI](source/user_guide/bulldozer_cli.md)
  - [Using Python API](source/user_guide/bulldozer_python_api.md)
  - [Using QGIS Plugin](source/user_guide/bulldozer_QGIS_plugin.md)
  - [Using Docker](source/user_guide/bulldozer_docker.md)
- [Bulldozer options](source/user_guide/bulldozer_options.md)
- [Bulldozer outputs](source/user_guide/bulldozer_outputs.md)
- [Input data preprocessing](source/user_guide/input_data_preprocessing.md)
- [Frequently Asked Questions (FAQ)](source/user_guide/faq.md)

### Tutorials

- [From LiDAR data to DTM](source/tutorials/from_lidar_to_dtm.md)
- [From satellite data to DTM](source/tutorials/from_optical_satellite_data_to_dtm.md)

### About

- [Contributing](source/CONTRIBUTING.md)
- [License](source/LICENSE..md)