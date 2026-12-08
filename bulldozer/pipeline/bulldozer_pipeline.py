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
This module is used to postprocess the DTM in order to improve its quality.
It required a DTM generated from Bulldozer.
"""

import argparse
import math
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Any

import argcomplete
import numpy as np
import rasterio
import yaml

# Drape cloth filter
import bulldozer.extraction.drape_cloth as dtm_extraction
from bulldozer._version import __version__
from bulldozer.eomultiprocessing.bulldozer_manager import BulldozerContextManager
from bulldozer.eomultiprocessing.utils import get_profile, read, read_and_get_profile, write
from bulldozer.pipeline.bulldozer_parameters import bulldozer_pipeline_params

# Postprocessing steps of Bulldozer
from bulldozer.postprocessing.contours import generate_contours
from bulldozer.postprocessing.dtm_below_dsm import ensure_dtm_below_dsm
from bulldozer.postprocessing.ndsm import compute_ndsm
from bulldozer.postprocessing.pits_filler import fill_pits
from bulldozer.postprocessing.preview import generate_preview

# Preprocessing steps of Bulldozer
from bulldozer.preprocessing.border_detection import border_detector
from bulldozer.preprocessing.dsm_filling import dsm_filler
from bulldozer.preprocessing.ground_detection import ground_anchors_detector
from bulldozer.preprocessing.regular_detection import regular_detector

# Building arguments parser
from bulldozer.utils.bulldozer_argparse import EXPERT_PARAM_KEY, OPT_PARAM_KEY, REQ_PARAM_KEY, BulldozerArgumentParser
from bulldozer.utils.bulldozer_logger import Runtime, init_logfile, setup_logger
from bulldozer.utils.config_parser import ConfigParser


@Runtime
def dsm_to_dtm(config_path: str | Path | None = None, **kwargs: Any) -> None:
    """
    Main pipeline orchestrator.

    Args:
        config_path: path to the config file
                     (YAML file expected, refers to the provided template in /conf).
        **kwargs: bulldozer parameters
                  (used if the user don't provide a configuration file).

    """
    # Retrieves Bulldozer settings from the config file, the CLI parameters or the Python API parameters
    params = retrieve_params(config_path, **kwargs)

    # If the target output directories does not exist, creates it
    os.makedirs(params["output_dir"], exist_ok=True)

    log_dir_path = Path(params["output_dir"], "logs")
    os.makedirs(log_dir_path, exist_ok=True)
    logger = setup_logger(log_dir_path)
    init_logfile()

    logger.debug(
        "Bulldozer input parameters: \n"
        + "".join("\t- " + str(key) + ": " + str(value) + "\n" for key, value in params.items())
    )

    with rasterio.open(params["dsm_path"]) as ds:
        logger.debug(
            "Input DSM profile: \n"
            + "".join("\t- " + str(key) + ": " + str(value) + "\n" for key, value in ds.profile.items())
        )

    # Warns the user that he/she provides parameters that are not used
    if "ignored_params" in params:
        logger.warning(
            f"The following input parameters are ignored: {params['ignored_params']}. "
            + "\nPlease refer to the documentation for the list of valid parameters."
        )

    # Retrieves the number of CPU if the number of available workers if
    # the user didn't provide a specific value
    if params["nb_max_workers"] is None:
        params["nb_max_workers"] = multiprocessing.cpu_count()
        logger.debug(
            '"nb_max_workers" parameter is not set. The default value is used:'
            + f" maximum number of available CPU core ({params['nb_max_workers']})."
        )

    logger.debug(f"Creates a pool of {params['nb_max_workers']} process in {params['mp_context']} context")

    with open(Path(log_dir_path, "used_conf.yaml"), "w") as used_conf:
        yaml.dump(params, used_conf, sort_keys=False)

    with BulldozerContextManager(params, tile_mode=True) as manager:
        # Open the input dsm that might be noisy and full of nodata and change nodata to nan...
        if manager.in_memory:
            dsm, input_profile = read_and_get_profile(params["dsm_path"])
            # Nodata value handling
            input_nodata = input_profile["nodata"]
            logger.debug(
                f"The provided nodata value is {input_nodata}. "
                + "Bulldozer will use nan as nodata during the pipeline run."
            )
            if input_nodata is None or not np.isnan(input_nodata):
                dsm[dsm == input_nodata] = np.nan
            clean_dsm_key = dsm  # cleaned_dsm_key is a numpy array
            del dsm
        else:
            input_profile = get_profile(params["dsm_path"])
            # Nodata value handling
            input_nodata = input_profile["nodata"]
            if input_nodata is None or not np.isnan(input_nodata):
                dsm = read(params["dsm_path"])
                dsm[dsm == input_nodata] = np.nan
                # we save the cleaned dsm, cleaned_dsm_key is the path to the file
                clean_dsm_profile = input_profile.copy()
                clean_dsm_profile["nodata"] = np.nan
                clean_dsm_key = manager.get_path("clean_dsm.tif", key=manager.tmp_key)
                write(dsm, clean_dsm_key, clean_dsm_profile)
                del dsm
            else:
                clean_dsm_key = params["dsm_path"]  # cleaned_dsm_key is the path to the input dsm

        pixel_size = abs(input_profile["transform"][0])

        # If the user doesn't provide an DSM altimetric accuracy, set it to default value: 2 * planimetric resolution
        if params["dsm_z_accuracy"] is None:
            params["dsm_z_accuracy"] = 2 * pixel_size
            logger.debug(
                '"dsm_z_accuracy" parameter is null, used default value: '
                + f"2*planimetric resolution ({params['dsm_z_accuracy']}m)."
            )

        # If the user-provided max_object_size is too large for the input DSM
        # Limit max_object_size based on the smallest spatial dimension of the input DSM.
        # The upper bound is computed as max(1, 2**(floor(log2(min_dimension)) - 2)).
        smallest_spatial_dimension = min(
            input_profile["width"] * abs(input_profile["transform"][0]),
            input_profile["height"] * abs(input_profile["transform"][4]),
        )
        max_max_object_size = max(1, 2 ** (math.floor(math.log2(smallest_spatial_dimension)) - 2))
        if max_max_object_size <= params["max_object_size"]:
            print(max_max_object_size)
            logger.error(
                f"For this MNS, max_object_size must be below {max_max_object_size}. Restart Bulldozer with a correct value of max_object_size : {ValueError}"
            )
            raise ValueError(
                f"For this MNS, max_object_size must be below {max_max_object_size}. Restart Bulldozer with a correct value of max_object_size."
            )

        logger.info("Preprocessing: Starting...")

        # Step 1: Compute the regular area mask
        # Take the maximum slope between the slope provided by the user (converted in meter) and the slope derived
        # from the altimetric dsm accuracy
        regular_slope: float = max(
            float(params["max_ground_slope"]) * pixel_size / 100.0,
            params["dsm_z_accuracy"],
        )

        regular_mask_key = regular_detector.detect_regular_areas(
            dsm_key=clean_dsm_key,
            dsm_profile=input_profile,
            regular_slope=regular_slope,
            max_object_size=params["max_object_size"],
            reg_filtering_iter=params["reg_filtering_iter"],
            manager=manager,
        )

        # Step 2: pre-process - Detect inner and border nodata masks
        border_nodata_mask_key, inner_nodata_mask_path = border_detector.detect_border_nodata(
            dsm_key=clean_dsm_key, dsm_profile=input_profile, manager=manager
        )

        # Step 3: pre-process - Fill the input DSM and compute the uncertainties
        filled_dsm_key = dsm_filler.fill_dsm(
            dsm_key=clean_dsm_key,
            regular_mask_key=regular_mask_key,
            border_nodata_mask_key=border_nodata_mask_key,
            dsm_profile=input_profile,
            max_object_size=params["max_object_size"],
            manager=manager,
        )

        del clean_dsm_key

        # Step 4 [optional]: extraction
        # post anchor mask computation (first drape cloth + terrain pixel detection)
        # Run a first drape cloth simulation to minimize the underestimation the terrain height (common issue)
        # All regular pixels where the diff Z is lower or equal than dtm_max_error meters will be labeled as
        # possible terrain points knowing that the drape cloth will be run again.
        if params["activate_ground_anchors"]:
            logger.info("First pass of a drape cloth filter: Starting...")
            dtm_key = dtm_extraction.drape_cloth(
                filled_dsm_key=filled_dsm_key,
                ground_mask_key=params["ground_mask_path"],
                filled_dsm_profile=input_profile,
                manager=manager,
                max_object_size=params["max_object_size"],
                prevent_unhook_iter=params["prevent_unhook_iter"],
                num_outer_iterations=params["num_outer_iter"],
                num_inner_iterations=params["num_inner_iter"],
                inter_dtm_filename="dtm_first_pass.tif",
            )
            logger.info("First pass of a drape cloth filter: Done.")

            ground_anchors_mask_key = ground_anchors_detector.detect_ground_anchors(
                intermediate_dtm_key=dtm_key,
                dsm_key=filled_dsm_key,
                regular_mask_key=regular_mask_key,
                ground_mask_path=params["ground_mask_path"],
                dsm_profile=input_profile,
                dsm_z_accuracy=params["dsm_z_accuracy"],
                manager=manager,
            )

        else:
            ground_anchors_mask_key = params["ground_mask_path"]

        del regular_mask_key

        logger.info("Preprocessing: Done.")

        # Step 5: extraction - Compute final DTM with post processed predicted terrain point
        logger.info("Main pass of a drape cloth filter: Starting...")
        dtm_key = dtm_extraction.drape_cloth(
            filled_dsm_key=filled_dsm_key,
            ground_mask_key=ground_anchors_mask_key,
            filled_dsm_profile=input_profile,
            manager=manager,
            max_object_size=params["max_object_size"],
            prevent_unhook_iter=params["prevent_unhook_iter"],
            num_outer_iterations=params["num_outer_iter"],
            num_inner_iterations=params["num_inner_iter"],
            inter_dtm_filename="dtm_second_pass.tif",
        )
        logger.info("Main pass of a drape cloth filter: Done.")

        del ground_anchors_mask_key, filled_dsm_key

        logger.info("Postprocessing: Starting...")

        # Step 6: post process - remove pits (includes clean DTM)
        dtm_key = fill_pits(
            dtm_key=dtm_key,
            border_nodata_mask_key=border_nodata_mask_key,
            dtm_profile=input_profile,
            nodata=input_nodata,
            manager=manager,
        )

        # Step 7 : post process - compare with DSM (optional) + computes nDSM (optional) + generate contour map (optional) + preview
        contours_path = None
        if params["enforce_dtm_below_dsm"] or params["generate_ndsm"] or params["generate_contour_map"]:
            if params["enforce_dtm_below_dsm"] or params["generate_ndsm"]:
                # Compute nodata mask
                nodata_mask = (
                    read(border_nodata_mask_key).astype(np.bool)
                    if isinstance(border_nodata_mask_key, str)
                    else border_nodata_mask_key
                )
                inner_nodata_mask = read(inner_nodata_mask_path)
                nodata_mask[:] = np.logical_or(nodata_mask, inner_nodata_mask)
                del inner_nodata_mask, border_nodata_mask_key
                dsm = read(params["dsm_path"]) if isinstance(params["dsm_path"], str) else params["dsm_path"]

            dtm = read(dtm_key) if isinstance(dtm_key, str) else dtm_key

            postprocess_dict = {}

            if params["enforce_dtm_below_dsm"]:
                dtm[:] = ensure_dtm_below_dsm(dsm, dtm, nodata_mask, input_profile, manager)
                postprocess_dict["dtm"] = dtm

            if params["generate_ndsm"]:
                dsm[:] = compute_ndsm(dsm, dtm, nodata_mask, input_nodata)
                postprocess_dict["ndsm"] = dsm

            if params["generate_contour_map"]:
                contours_path = generate_contours(
                    dtm=dtm,
                    dtm_profile=input_profile,
                    nodata=input_nodata,
                    manager=manager,
                    interval=params["contour_interval"],
                )

            if params["enforce_dtm_below_dsm"] or params["generate_ndsm"]:
                del nodata_mask

            if "dtm" in postprocess_dict.keys():
                dtm_key = postprocess_dict["dtm"]

            logger.info("Postprocessing: Done.")

        else:
            del border_nodata_mask_key

        # Step 8 : post-process - write outputs
        logger.info("Writing DTM...")
        dtm_filename = "dtm.tif"
        if isinstance(dtm_key, str):
            # DTM has already been written in tmp folder
            manager.move_tif(dtm_key, dtm_filename, key="out")
        else:  # DTM is a numpy array
            manager.write_tif(dtm_key, dtm_filename, input_profile, key="out")

        # Step 9: post-process - generate preview
        if not params["skip_preview"]:
            dtm_path = manager.get_path(dtm_filename, "out")
            generate_preview(
                dtm_key=dtm_path,
                manager=manager,
                contours_path=contours_path,
            )

        if params["generate_ndsm"]:
            ndsm = postprocess_dict["ndsm"]
            del postprocess_dict, dtm_key
            logger.info("Writing nDSM...")
            manager.write_tif(ndsm, "ndsm.tif", input_profile, key="out")

        logger.info(f"DTM Extraction: Done. Result here: {manager.get_path(dtm_filename, key='out')}")


def retrieve_params(config_path: str | Path | None = None, **kwargs: int) -> dict:
    """
    Defines the input parameters based on the provided configuration file (if provided),
    or the kwargs (CLI or Python API).
    For the missing parameters the Bulldozer default values are used.

    Args:
        config_path: path to the config file
                     (YAML file expected, refers to the provided template in /conf).
        **kwargs: list of expected arguments if the user doesn't provide a configuration
                file. Refers to the documentation to get the full parameter list.

    Returns:
        the dict containing the input parameters.
    """
    # Parameters used in the main pipeline
    bulldozer_params = {}

    # Parameters provided by the user
    input_params = {}

    # Config file case
    if config_path:
        config_path = Path(config_path)

        # Configuration file format check
        if config_path.suffix not in {".yaml", ".yml"}:
            raise ValueError(
                'Expected yaml configuration file: "config_path" argument should '
                + f"be a path to a Yaml file (here: {config_path})"
            )

        # Configuration file existence check
        if not config_path.is_file():
            raise FileNotFoundError(f'The input configuration file "{config_path}" doesn\'t exist')

        # Retrieves all the settings
        parser = ConfigParser(False)
        input_params = parser.read(str(config_path))

        # Overrides with CLI parameters provided by the user
        input_params.update(kwargs)

        # Check if all required parameters are defined
        for param in bulldozer_pipeline_params[REQ_PARAM_KEY]:
            if param.name not in input_params.keys() or input_params[param.name] is None:
                if not param.value_label:
                    value = "<bool_value>"
                elif "path" in param.value_label.lower():
                    value = f'"{param.value_label.lower()}"'
                else:
                    value = param.value_label.lower()
                raise ValueError(
                    f"No {param.label.lower()} provided or invalid YAML key syntax. \nExpected: {param.name}={value}"
                )
            bulldozer_params[param.name] = input_params[param.name]

    else:
        # User directly provides the input parameters (kwargs)
        input_params = kwargs

        # Check if all required parameters are defined
        errors = ""
        api_args = []
        cli_command = "bulldozer"
        for param in bulldozer_pipeline_params[REQ_PARAM_KEY]:
            if param.name not in input_params or input_params[param.name] is None:
                errors += f"No {param.label.lower()} provided.\n"
            else:
                bulldozer_params[param.name] = input_params[param.name]

            # complete exception message in case of missing parameter
            cli_command += f" -{param.name} {param.value_label}"
            if not param.value_label:
                api_args.append(f"{param.name}=<bool_value>")
            elif "path" in param.value_label.lower():
                api_args.append(f'{param.name}="{param.value_label.lower()}"')
            else:
                api_args.append(f"{param.name}={param.value_label.lower()}")

        if errors:
            str_api_args = ", ".join(api_args)
            raise ValueError(
                f"{errors} Minimum parameters expected: "
                f"\n\t-Python API: dsm_to_dtm({str_api_args})\n\t-CLI: {cli_command}"
            )

    # For each optional parameters of Bulldozer
    # check if the user provide a specific value,
    # otherwise retrieve the default value from bulldozer_pipeline_params
    for param in bulldozer_pipeline_params[OPT_PARAM_KEY] + bulldozer_pipeline_params[EXPERT_PARAM_KEY]:
        bulldozer_params[param.name] = (
            input_params[param.name] if param.name in input_params.keys() else param.default_value
        )

    # Retrieves ignored provided parameters (parameters not used by bulldozer)
    all_params = [param.name for group, params in bulldozer_pipeline_params.items() for param in params]

    ignored_params = {key for key in input_params.keys() if key not in all_params}

    if len(ignored_params) > 0:
        bulldozer_params["ignored_params"] = ", ".join(ignored_params)

    return bulldozer_params


def get_parser() -> BulldozerArgumentParser:
    """
    Argument parser for Bulldozer (CLI).

    Returns:
        the parser.
    """
    short_lu = "-lu"
    long_lu = "--long_usage"
    short_expert = "-ex"
    long_expert = "--expert_mode"

    # Create parser
    parser = BulldozerArgumentParser(
        description="Bulldozer: CNES pipeline designed to extract DTM from DSM",
        epilog=f"Note: prog {short_lu} or prog {long_lu} for full help. \n      "
        f"prog {short_expert} or prog {long_expert} for "
        f"full help with expert parameters.",
        add_help=False,
    )

    # Global positional argument
    # nargs to make it optional for launch using CLI parameters
    parser.add_argument("config_path", type=str, nargs="?", help="Input configuration file.")

    # Common optional arguments for full help and version number
    parser.add_argument("-h", "--help", action="help", help="Show short help message and exit.")
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show program's version number and exit.",
    )
    parser.add_argument(
        short_lu,
        long_lu,
        action="store_true",
        help="Show complete help message and exit.",
    )
    parser.add_argument(
        short_expert,
        long_expert,
        action="store_true",
        help="Show complete help message with expert parameters and exit.",
    )

    # Add bulldozer parameters and split them into required and optional groups
    for group_name, list_params in bulldozer_pipeline_params.items():
        group = parser.add_argument_group(description=group_name)
        for param in list_params:
            # Add argument with the correct store action
            if param.param_type is bool:
                if param.default_value is False:
                    group.add_argument(
                        f"-{param.alias}",
                        f"--{param.name}",
                        action="store_true",
                        default=argparse.SUPPRESS,
                        help=param.description,
                    )
                else:
                    group.add_argument(
                        f"-{param.alias}",
                        f"--{param.name}",
                        action="store_false",
                        default=argparse.SUPPRESS,
                        help=param.description,
                    )
            else:
                group.add_argument(
                    f"-{param.alias}",
                    f"--{param.name}",
                    type=param.param_type,
                    metavar=param.value_label,
                    action="store",
                    default=argparse.SUPPRESS,
                    choices=param.choices,
                    help=param.description,
                )

    return parser


def bulldozer_cli() -> None:
    """
    Call bulldozer main pipeline.
    """
    # Get arguments
    parser = get_parser()
    argcomplete.autocomplete(parser)
    args = parser.parse_args()

    # Check for long help then delete long help argument
    if args.expert_mode:
        parser.print_help(long_help=True, expert_mode=True)
        sys.exit(0)
    if args.long_usage:
        parser.print_help(long_help=True)
        sys.exit(0)
    del args.expert_mode
    del args.long_usage

    # Execute bulldozer pipeline
    dsm_to_dtm(**vars(args))


if __name__ == "__main__":
    bulldozer_cli()
