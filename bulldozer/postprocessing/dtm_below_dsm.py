#!/usr/bin/env python
#
# Copyright (c) 2022-2026 Centre National d'Etudes Spatiales (CNES).
#
# This file is part of Bulldozer
# (see https://github.com/CNES/bulldozer).
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This module is used to apply postprocessing on DTM.
"""

import numpy as np

from bulldozer.utils.bulldozer_logger import logger


def ensure_dtm_below_dsm(dsm: np.ndarray, dtm: np.ndarray, nodata_mask: bool) -> np.ndarray:
    """
    This method ensures that the DTM is lower than or equal to the DSM and returns the cleaned DTM

    Args:
        dsm: input DSM.
        dtm: DTM to clean.
        nodata_mask: nodata mask.
        nodata: DTM nodata value (if nan, the nodata is set to default value: -32768.0).
        dsm: input DSM. (optional)

    Returns:
        The cleaned DTM.

    """
    logger.info("Ensuring DTM <= DSM...")
    np.minimum(dtm, dsm, out=dtm, where=~nodata_mask)

    return dtm
