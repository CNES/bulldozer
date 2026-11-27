# Parallel computing

Bulldozer supports parallelization. It has its own module “eomultiprocessing” which can divide the input DSM into multiple tiles and optimize processing.

This page explains how this parallelization works.

---

## Overview

Bulldozer uses only multiprocessing, not multithreading. This multiprocessing relies on the Python [multiprocessing](https://docs.python.org/3/library/multiprocessing.html) library. A process pool is created at the start of execution, but only certain functions are parallelized, mainly those that contain Cython functions. For these functions, the inputs are divided into tiles, and the processing is distributed among all the workers.

The user can specify the number of workers to use with the `nb_max_workers` option. If this number is not specified, it defaults to the number of workers available on the machine. Bulldozer runs using multiprocessing when the number of workers is greater than 1,  

###Multiprocessing context
It exists three ways to create and manage workers processes : *spawn*, *fork* and *forkserver*. All three are supported by Bulldozer, which uses the method provided by the OS by default.

The user can override this using the `mp_context` option. Note that, since the process pool is created at the start of execution, there are few differences between these contexts.

### Tiling
EOmultiprocessing can divide the input image into tiles or horizontal or vertical strips. Their size is determined by the number of workers used or can be set manually.

The tiling mode and size are defined by Bulldozer and cannot be modified by the user.

### Memory usage

By default, all inputs and outputs of parallelized functions are stored in memory. This can result in memory duplication at times.

To reduce memory usage, the user can enable intermediate writing using the `intermediate_write` option. In this mode, each process reads from and writes to the tile it is processing. This reduces memory usage but significantly increases the number of I/O operations.


