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

from bulldozer.eomultiprocessing.bulldozer_manager import BulldozerContextManager
from bulldozer.utils.bulldozer_logger import Runtime, logger
from bulldozer.utils.helper import ubyte_profile_1bit


@Runtime
def ensure_dtm_below_dsm(
    dsm: np.ndarray, dtm: np.ndarray, nodata_mask: np.ndarray, dsm_profile: dict, manager: BulldozerContextManager
) -> np.ndarray:
    """
    This method ensures that the DTM is lower than or equal to the DSM and returns the cleaned DTM

    Args:
        dsm: input DSM.
        dtm: DTM to clean.
        nodata_mask: nodata mask.
        dsm_profile: Profile of the input DSM

    Returns:
        The cleaned DTM.

    """
    logger.info("Ensuring DTM <= DSM...")

    if manager.dev_mode:
        dsm_below_dtm_mask = (dsm < dtm) & ~nodata_mask
        dsm_below_dtm_filename = "dsm_below_dtm_mask.tif"
        dsm_below_dtm_profile = ubyte_profile_1bit(dsm_profile)
        manager.write_tif(dsm_below_dtm_mask, dsm_below_dtm_filename, dsm_below_dtm_profile)

    np.minimum(dtm, dsm, out=dtm, where=~nodata_mask)

    return dtm
