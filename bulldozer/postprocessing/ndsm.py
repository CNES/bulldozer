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
This module generates nDSM.
"""

import numpy as np

from bulldozer.utils.bulldozer_logger import Runtime, logger


@Runtime
def compute_ndsm(dsm: np.ndarray, dtm: np.ndarray, nodata_mask: bool, nodata: float) -> np.ndarray:
    """
    This method computes the nDSM.

    Args:
        dsm: input DSM.
        dtm: input DTM.
        nodata_mask: nodata mask.
        nodata: DSM nodata value.

    Returns:
        tThe normalized DSM.

    """
    logger.info("nDSM processing...")
    dsm[:] = dsm - dtm
    dsm[nodata_mask] = nodata

    return dsm
