# Frequently Asked Questions (FAQ)

### What is the difference between a DSM and a DTM?

#### Digital Surface Model (DSM)

A Digital Surface Model (DSM) represents the elevation of the visible surface as observed by a sensor, whether the sensor is mounted on an aircraft, a drone, or a satellite.

For satellite sensors, the large distance to the observed area means that they generally only capture the uppermost visible surface of objects. The resulting elevation data can therefore be represented as a 2.5D model rather than a full 3D model: for each horizontal position `(x, y)` in the scene, only a single elevation value `z` is stored. 

**Bulldozer** only accepts 2.5D raster DSMs as input in GeoTIFF (`.tif` or `.tiff`) format. Therefore, if you want to use **Bulldozer** to process a point cloud acquired by a LiDAR sensor, you must first convert the point cloud into a raster DSM, as described in the [corresponding tutorial](input_data_preprocessing.md#handle-point-cloud-pc-format-dsm).

#### Digital Terrain Model (DTM)

A Digital Terrain Model (DTM) represents the elevation of the bare ground. In areas containing above-ground objects such as buildings or trees, we rely on tools such as **Bulldozer** to estimate the elevation of the underlying terrain.

#### Normalized Digital Surface Model (nDSM)

Another type of elevation model is the normalized Digital Surface Model (nDSM), also known as a Digital Height Model (DHM). It represents the height of above-ground objects relative to the local terrain.
An nDSM is obtained by subtracting the DTM from the DSM:
```
nDSM = DSM - DTM
```

This removes the effect of the local terrain elevation and provides the relative height of objects above the ground.

The illustration below shows the difference between a DSM, a DTM, and an nDSM:

   <div align="left">
       <img src="https://raw.githubusercontent.com/CNES/bulldozer/master/docs/source/images/user_guide/faq/diff_DSM_DTM_nDSM.png" width="400">
   </div>


### Can I process very large DSMs?

Yes. **Bulldozer** was designed to process large satellite DSMs, typically up to 50,000 × 50,000 pixels.

It can scale to large datasets as long as sufficient computational resources are available, particularly in terms of RAM and CPU cores. The amount of memory required depends on the input DSM size and the processing configuration.


### Can I use Bulldozer without a ground mask?

Yes. **Bulldozer** is primarily a morphological DTM extraction method and does not require any external data in addition to the input DSM.

A ground mask can help the method identify stable ground points and may improve the final result. However, the quality of the provided mask is critical: **Bulldozer** considers all pixels identified as ground in the input mask to be reliable.
If your ground-point detection tends to be overly permissive, you may consider eroding the ground mask to remove false detections. This can be particularly useful for segmentation models such as U-Net, which may tend to "bleed" over object boundaries.


### How should I choose the maximum object size?

The default value of the `max_object_size` parameter is **16** meters. It corresponds to a standard cloth stiffness that is generally suitable for separating buildings and other above-ground objects from the ground.
If you find that the cloth is too flexible and tends to sink into structures, you should increase the `max_object_size` value. When increasing it, use the next higher power of two above 16, i.e. **32**, **64**, or **128**.
If you provide a value that is not a power of two, **Bulldozer** will use the closest power-of-two value.
Conversely, if the cloth is too stiff and you want it to be more flexible, reduce `max_object_size` below the default value, typically to **8** or **4**.

As a general rule:

- Increase `max_object_size` → a stiffer cloth, adapted for huge above-ground elements such as forests.
- Decrease `max_object_size` → a more flexible cloth, better if you want to capture small above-ground elements such as a short embankment.


### How many CPU cores should I use?

This depends on the computational resources available to you.

By default, **Bulldozer** uses all CPU cores available on the machine running the process. When running on a computing cluster, it is recommended to explicitly limit the number of workers to the number of CPU cores allocated to your job. Otherwise, **Bulldozer** may detect all CPU cores available on the host machine rather than only the cores reserved for your job, potentially resulting in resource contention with other jobs.

### What is the difference between `mem` and `no-mem`?

This option controls how intermediate processing data is handled and, in particular, the amount of intermediate file I/O.

If you are running **Bulldozer** on a system where I/O performance may become a bottleneck, such as a cloud infrastructure or a network file system, the `mem` option is recommended. It minimizes intermediate file writes by keeping intermediate data in memory.
However, using `mem` requires sufficient RAM to hold the intermediate data generated during processing. For large DSMs, this can significantly increase memory requirements.


### Can I use the same configuration from the CLI and the QGIS plugin?

Yes. The same configuration can be used with both the CLI and the QGIS plugin.

You can also:

- Use a configuration file generated with the [QGIS plugin](bulldozer_QGIS_plugin.md#generating-a-configuration-file) from the CLI.
- Import a configuration file previously used with the CLI into the QGIS plugin using the [dedicated interface](bulldozer_QGIS_plugin.md#using-a-configuration-file).
