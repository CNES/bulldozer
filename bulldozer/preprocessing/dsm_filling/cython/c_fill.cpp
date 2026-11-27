 /*Copyright (c) 2022-2026 Centre National d'Etudes Spatiales (CNES).

 This file is part of Bulldozer
 (see https://github.com/CNES/bulldozer).

 Licensed under the Apache License, Version 2.0 (the "License");
 you may not use this file except in compliance with the License.
 You may obtain a copy of the License at

     http://www.apache.org/licenses/LICENSE-2.0

 Unless required by applicable law or agreed to in writing, software
 distributed under the License is distributed on an "AS IS" BASIS,
 WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 See the License for the specific language governing permissions and
 limitations under the License.*/

 #include "c_fill.h"

namespace bulldozer {

    void iterativeFilling(float * dsm,
                          unsigned char * borderNodataMask,
                          unsigned int dsmHeight,
                          unsigned int dsmWidth,
                          int numIterations) {

        const unsigned int xSize = dsmWidth;
        const unsigned int ySize = dsmHeight;
        const unsigned int xSizeWithMargin = xSize + 2;
        const unsigned int ySizeWithMargin = ySize + 2;

        int nbgoodNeighbor = 3;
        double diagWeight = 1 / sqrt(2);

        std::ptrdiff_t position;
        std::ptrdiff_t invMaskPosition;
        std::ptrdiff_t neighborPosition;
        std::ptrdiff_t invMaskNeighborPosition;

        int corrected;
        bool hasNoData;
        int goodNeighbor;
        double totalWeight;
        double newValue;

        // Create invMask with a margin of 1 with nodata to avoid border checks
        std::unique_ptr<unsigned char[]> invMask(new unsigned char[ySizeWithMargin * xSizeWithMargin]);
        // 0: border nodata or margin ; 1: to correct ; 2: corrected during the previous or current iteration ; 3: valid pixel in the input DSM
        const char valueBorderNodata = 0;
        const char valuePixelToCorrect = 1;
        const char valuePixelJustCorrected = 2;
        const char valueValidPixel = 3;

        // Initialize invMask to 3
        std::memset(invMask.get(), valueValidPixel, ySizeWithMargin * xSizeWithMargin);

        // Update nodata pixels in invMask
        if (borderNodataMask) {
            // With a border nodata mask
            for (long int y=0; y<ySize; y++) {
                position = y * xSize;
                for (long int x=0; x<xSize; x++, ++position) {

                    if (borderNodataMask[position] == 1) {
                        invMaskPosition = position + xSize + 2*(y+1) + 1;
                        invMask[invMaskPosition] = valueBorderNodata;  // border nodata
                    } else if (std::isnan(dsm[position])) {
                        invMaskPosition = position + xSize + 2*(y+1) + 1;
                        invMask[invMaskPosition] = valuePixelToCorrect;  // pixel to correct
                    }
                }
            }
        } else {
            // Without a border nodata mask
            for (long int y=0; y<ySize; y++) {
                position = y * xSize;
                for (long int x=0; x<xSize; x++, ++position) {

                    if (std::isnan(dsm[position])) {
                        invMaskPosition = position + xSize + 2*(y+1) + 1;
                        invMask[invMaskPosition] = valuePixelToCorrect;  // pixel to correct
                    }
                }
            }
        }

        // Initialize top and bottom margins
        for (long int x=0; x<xSizeWithMargin; ++x) {
            invMask[x] = valueBorderNodata;
            invMask[(ySizeWithMargin - 1) * xSizeWithMargin + x] = valueBorderNodata;
        }
        // Initialize left and right margins
        for (long int y=1; y<ySizeWithMargin-1; ++y) {
            invMask[y * xSizeWithMargin] = valueBorderNodata;
            invMask[(y + 1) * xSizeWithMargin - 1] = valueBorderNodata;
        }

        // Iterate over numIteration
        for (int k = 0; k < numIterations; ++k) {
            corrected = 0;
            hasNoData = false;

            for (long int y=1; y<=ySize; y++) {
                invMaskPosition = y * xSizeWithMargin + 1;
                for (long int x=1; x<=xSize; x++, ++invMaskPosition) {

                    if (invMask[invMaskPosition] == valuePixelToCorrect) {
                        hasNoData = true;
                        goodNeighbor = 0;
                        totalWeight = 0.0;
                        newValue = 0.0;

                        position = invMaskPosition - xSize - 2*y - 1;

                        // upper neighbors
                        invMaskNeighborPosition = invMaskPosition - xSizeWithMargin;
                        neighborPosition = position - xSize;
                        if (invMask[invMaskNeighborPosition - 1] == valueValidPixel) {
                            ++goodNeighbor;
                            totalWeight += diagWeight;
                            newValue += diagWeight * dsm[neighborPosition - 1];
                        }
                        if (invMask[invMaskNeighborPosition] == valueValidPixel) {
                            ++goodNeighbor;
                            totalWeight += 1.0;
                            newValue += 1.0 * dsm[neighborPosition];
                        }
                        if (invMask[invMaskNeighborPosition + 1] == valueValidPixel) {
                            ++goodNeighbor;
                            totalWeight += diagWeight;
                            newValue += diagWeight * dsm[neighborPosition + 1];
                        }
                        // left neighbor
                        if (invMask[invMaskPosition - 1] == valueValidPixel) {
                            ++goodNeighbor;
                            totalWeight += 1.0;
                            newValue += 1.0 * dsm[position - 1];
                        }
                        // right neighbor
                        if (invMask[invMaskPosition + 1] >= valuePixelJustCorrected) {
                            ++goodNeighbor;
                            totalWeight += 1.0;
                            newValue += 1.0 * dsm[position + 1];
                        }
                        // below neighbors
                        invMaskNeighborPosition = invMaskPosition + xSizeWithMargin;
                        neighborPosition = position + xSize;
                        if (invMask[invMaskNeighborPosition - 1] >= valuePixelJustCorrected) {
                            ++goodNeighbor;
                            totalWeight += diagWeight;
                            newValue += diagWeight * dsm[neighborPosition - 1];
                        }
                        if (invMask[invMaskNeighborPosition] >= valuePixelJustCorrected) {
                            ++goodNeighbor;
                            totalWeight += 1.0;
                            newValue += 1.0 * dsm[neighborPosition];
                        }
                        if (invMask[invMaskNeighborPosition + 1] >= valuePixelJustCorrected) {
                            ++goodNeighbor;
                            totalWeight += diagWeight;
                            newValue += diagWeight * dsm[neighborPosition + 1];
                        }

                        // Check valid neighbors
                        if (goodNeighbor >= nbgoodNeighbor) {
                            ++corrected;
                            dsm[position] = newValue / totalWeight;
                            invMask[invMaskPosition] = valuePixelJustCorrected;
                        }
                    } else if (invMask[invMaskPosition] == valuePixelJustCorrected) {
                        // Pixel corrected during the previous iteration
                        invMask[invMaskPosition] = valueValidPixel;
                    }
                }
            }

            if (!hasNoData || corrected == 0) {
                break;
            }
        }
    }
} // end of namespace bulldozer

