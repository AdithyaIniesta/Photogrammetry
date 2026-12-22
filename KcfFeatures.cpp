// Includes the KcfFeatures class declaration, constants, and method signatures.
#include "KcfFeatures.h"

// Provides std::min and std::max for boundary clamping and truncation.
#include <algorithm>

// Provides std::cos, std::fabs, std::sqrt, std::log, std::atan2, and std::floor.
#include <cmath>

// Provides std::vector for the temporary normalized-bin buffer.
#include <vector>

// Enters the root namespace for the vision/tracking library.
namespace cr
{

// Enters the visual tracker namespace where KcfCore and CvTracker live.
namespace vtracker
{

// Defines pi locally because M_PI is not part of standard C++ (missing on MSVC without _USE_MATH_DEFINES).
static constexpr float kPi = 3.14159265358979323846f;

// Precomputes the downsampled cell grid dimensions and the 2D Hann cosine window.
void KcfFeatures::configure(int windowWidth, int windowHeight,
                            // Target bounding-box width in search-window pixels.
                            float objectWidthInWindowPixels,
                            // Target bounding-box height in search-window pixels.
                            float objectHeightInWindowPixels)
{
    // Stores the full input search window width in pixels (e.g., 256).
    m_windowWidth = windowWidth;

    // Stores the full input search window height in pixels (e.g., 256).
    m_windowHeight = windowHeight;

    // Computes horizontal cell count by dividing window width by 4-pixel cells (clamped to >= 1).
    m_cellGridWidth = std::max(1, windowWidth / kCellSizePixels);

    // Computes vertical cell count by dividing window height by 4-pixel cells (clamped to >= 1).
    m_cellGridHeight = std::max(1, windowHeight / kCellSizePixels);

    // Calculates the total number of cells in the downsampled 2D grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Allocates and zero-initializes the 2D spatial cosine window buffer.
    m_spatialCosineWindow.assign(totalCells, 0.0f);

    // Converts the target object's pixel width into cell units.
    const float objectWidthInCells = objectWidthInWindowPixels / (float)kCellSizePixels;

    // Converts the target object's pixel height into cell units.
    const float objectHeightInCells = objectHeightInWindowPixels / (float)kCellSizePixels;

    // Restricts horizontal cosine support to ~2.5x object width (clamped between 8 cells and grid width).
    const float activeSupportWidth = std::min((float)m_cellGridWidth, std::max(8.0f, 2.5f * objectWidthInCells));

    // Restricts vertical cosine support to ~2.5x object height (clamped between 8 cells and grid height).
    const float activeSupportHeight = std::min((float)m_cellGridHeight, std::max(8.0f, 2.5f * objectHeightInCells));

    // Computes the horizontal center coordinate of the cell grid.
    const float centerCellX = (float)m_cellGridWidth * 0.5f;

    // Computes the vertical center coordinate of the cell grid.
    const float centerCellY = (float)m_cellGridHeight * 0.5f;

    // Iterates over every row of the downsampled cell grid.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Computes normalized vertical distance [-1, 1] from the grid center to the support edge.
        const float normalizedDistanceY = ((float)cellY + 0.5f - centerCellY) / (activeSupportHeight * 0.5f);

        // Evaluates the 1D Hann cosine weight along Y (zero outside the active support region).
        const float weightY =
            std::fabs(normalizedDistanceY) >= 1.0f ? 0.0f : 0.5f + 0.5f * std::cos(kPi * normalizedDistanceY);

        // Iterates over every column of the downsampled cell grid.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Computes normalized horizontal distance [-1, 1] from the grid center to the support edge.
            const float normalizedDistanceX = ((float)cellX + 0.5f - centerCellX) / (activeSupportWidth * 0.5f);

            // Evaluates the 1D Hann cosine weight along X (zero outside the active support region).
            const float weightX =
                std::fabs(normalizedDistanceX) >= 1.0f ? 0.0f : 0.5f + 0.5f * std::cos(kPi * normalizedDistanceX);

            // Stores the separable 2D Hann window product (weightX * weightY) at this cell.
            m_spatialCosineWindow[(size_t)cellY * m_cellGridWidth + cellX] = weightX * weightY;
        }
    }
}

// Extracts 11 normalized HOG + Luma feature planes from a row-major float luma window.
void KcfFeatures::extract(const std::vector<float> &lumaWindow,
                          // Output channel-major feature planes [11][cellGridWidth * cellGridHeight].
                          std::vector<std::vector<float>> &channelFeaturePlanes) const
{
    // Computes total number of cells in the output grid.
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Resizes the outer vector to hold all 11 feature channels.
    channelFeaturePlanes.resize(kChannelCount);

    // Allocates and zeroes each channel plane so bin accumulation starts cleanly from zero.
    for (int channelIndex = 0; channelIndex < kChannelCount; ++channelIndex)
        channelFeaturePlanes[channelIndex].assign(totalCells, 0.0f);

    // Guards against uninitialized dimensions or undersized input buffers.
    if (m_windowWidth <= 2 || m_windowHeight <= 2 || lumaWindow.size() < (size_t)m_windowWidth * m_windowHeight)
        return;

    // Precomputes scale factor mapping unsigned gradient angles [0, pi) into [0, 9) bins.
    constexpr float kRadiansToBins = (float)kOrientationBins / kPi;

    // Precomputes reciprocal of cell pixel area (1 / 16 for 4x4 cells) for fast averaging.
    constexpr float kCellAreaInverse = 1.0f / (float)(kCellSizePixels * kCellSizePixels);

    // Defines small numerical floor to prevent division by zero during normalization.
    constexpr float kEpsilon = 1e-5f;

    // Stores per-cell average log-luma values before global zero-mean/unit-variance normalization.
    std::vector<float> cellMeanLogLuma(totalCells, 0.0f);

    // Accumulates the sum of all cell log-luma averages to compute the window-wide mean.
    double globalLogLumaSum = 0.0;

    // 1. Loops over every cell row to compute pixel gradients and log-luma intensity.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Computes the top pixel row index of the current 4x4 cell.
        const int startPixelY = cellY * kCellSizePixels;

        // Loops over every cell column in the current row.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Computes the left pixel column index of the current 4x4 cell.
            const int startPixelX = cellX * kCellSizePixels;

            // Computes the flat 1D array offset for the current cell.
            const size_t cellIndex = (size_t)cellY * m_cellGridWidth + cellX;

            // Accumulates log(1 + intensity) across all 16 pixels inside this cell.
            double cellLogLumaAccumulator = 0.0;

            // Iterates over the 4 pixel rows inside the current cell.
            for (int localY = 0; localY < kCellSizePixels; ++localY)
            {
                // Clamps pixel Y coordinate inside [0, windowHeight - 1].
                const int pixelY = std::min(startPixelY + localY, m_windowHeight - 1);

                // Computes clamped neighbor row above for central difference gradient.
                const int prevPixelY = std::max(0, pixelY - 1);

                // Computes clamped neighbor row below for central difference gradient.
                const int nextPixelY = std::min(m_windowHeight - 1, pixelY + 1);

                // Iterates over the 4 pixel columns inside the current cell.
                for (int localX = 0; localX < kCellSizePixels; ++localX)
                {
                    // Clamps pixel X coordinate inside [0, windowWidth - 1].
                    const int pixelX = std::min(startPixelX + localX, m_windowWidth - 1);

                    // Computes clamped neighbor column to the left for central difference gradient.
                    const int prevPixelX = std::max(0, pixelX - 1);

                    // Computes clamped neighbor column to the right for central difference gradient.
                    const int nextPixelX = std::min(m_windowWidth - 1, pixelX + 1);

                    // Reads the raw luma intensity at (pixelX, pixelY).
                    const float centerIntensity = lumaWindow[(size_t)pixelY * m_windowWidth + pixelX];

                    // Compresses dynamic range via log(1 + I) for shadow/lighting invariance.
                    const float logIntensity = std::log(1.0f + std::max(0.0f, centerIntensity));

                    // Adds the pixel's log-luma to the cell's running total.
                    cellLogLumaAccumulator += (double)logIntensity;

                    // Computes horizontal central-difference gradient dI/dx.
                    const float gradientX = lumaWindow[(size_t)pixelY * m_windowWidth + nextPixelX] -
                                            lumaWindow[(size_t)pixelY * m_windowWidth + prevPixelX];

                    // Computes vertical central-difference gradient dI/dy.
                    const float gradientY = lumaWindow[(size_t)nextPixelY * m_windowWidth + pixelX] -
                                            lumaWindow[(size_t)prevPixelY * m_windowWidth + pixelX];

                    // Computes Euclidean gradient magnitude sqrt(dx^2 + dy^2).
                    const float gradientMagnitude = std::sqrt(gradientX * gradientX + gradientY * gradientY);

                    // Computes signed gradient orientation angle in radians (-pi, pi].
                    float orientationRadians = std::atan2(gradientY, gradientX);

                    // Wraps negative angles by +pi so opposite edge polarities share the same bin [0, pi).
                    if (orientationRadians < 0.0f)
                        orientationRadians += kPi;

                    // Guards against floating-point rounding hitting exactly pi.
                    if (orientationRadians >= kPi)
                        orientationRadians -= kPi;

                    // Scales orientation angle into continuous bin coordinates [0.0, 9.0).
                    const float continuousBin = orientationRadians * kRadiansToBins;

                    // Identifies the lower adjacent integer orientation bin index.
                    const int lowerBin = ((int)std::floor(continuousBin)) % kOrientationBins;

                    // Identifies the upper adjacent integer orientation bin index with wrap-around.
                    const int upperBin = (lowerBin + 1) % kOrientationBins;

                    // Computes linear interpolation weight for the upper bin.
                    const float upperWeight = continuousBin - std::floor(continuousBin);

                    // Computes linear interpolation weight for the lower bin.
                    const float lowerWeight = 1.0f - upperWeight;

                    // Votes weighted gradient magnitude into the lower orientation bin.
                    channelFeaturePlanes[lowerBin][cellIndex] += gradientMagnitude * lowerWeight * kCellAreaInverse;

                    // Votes weighted gradient magnitude into the upper orientation bin.
                    channelFeaturePlanes[upperBin][cellIndex] += gradientMagnitude * upperWeight * kCellAreaInverse;
                }
            }

            // Computes the mean log-luma intensity of the 4x4 cell.
            const float averageCellLogLuma = (float)(cellLogLumaAccumulator * (double)kCellAreaInverse);

            // Stores the cell's mean log-luma for channel 10 normalization.
            cellMeanLogLuma[cellIndex] = averageCellLogLuma;

            // Accumulates into the window-wide log-luma sum.
            globalLogLumaSum += (double)averageCellLogLuma;
        }
    }

    // 2. Computes the global mean log-luma across all cells in the search window.
    const float globalLogLumaMean = (float)(globalLogLumaSum / (double)totalCells);

    // Accumulates squared deviations from the global mean to compute variance.
    double globalLogLumaVarianceSum = 0.0;

    // Loops over all cells to sum squared log-luma deviations.
    for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
    {
        // Computes deviation of this cell's log-luma from the window mean.
        const double difference = (double)(cellMeanLogLuma[cellIndex] - globalLogLumaMean);

        // Adds squared deviation to the variance accumulator.
        globalLogLumaVarianceSum += difference * difference;
    }

    // Computes reciprocal standard deviation (1 / (std + eps)) for unit-variance scaling.
    const float inverseLogLumaStdDev =
        1.0f / ((float)std::sqrt(globalLogLumaVarianceSum / (double)totalCells) + kEpsilon);

    // Holds normalized bins separately so pass 3 never reads a neighbour that was already overwritten.
    std::vector<float> normalizedOrientationBins((size_t)kOrientationBins * totalCells, 0.0f);

    // 3. Applies 3x3 neighborhood L2-Hys contrast normalization and 2D Hann windowing.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Clamps top neighbor cell row for 3x3 block normalization.
        const int topCellY = std::max(0, cellY - 1);

        // Clamps bottom neighbor cell row for 3x3 block normalization.
        const int bottomCellY = std::min(m_cellGridHeight - 1, cellY + 1);

        // Loops over every cell column in the current row.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Clamps left neighbor cell column for 3x3 block normalization.
            const int leftCellX = std::max(0, cellX - 1);

            // Clamps right neighbor cell column for 3x3 block normalization.
            const int rightCellX = std::min(m_cellGridWidth - 1, cellX + 1);

            // Computes flat 1D index of the center cell being normalized.
            const size_t cellIndex = (size_t)cellY * m_cellGridWidth + cellX;

            // Accumulates squared orientation bin magnitudes across the 3x3 cell neighborhood.
            float neighborhoodEnergySquared = 0.0f;

            // Loops over the 3x3 neighborhood rows.
            for (int neighborY = topCellY; neighborY <= bottomCellY; ++neighborY)
            {
                // Loops over the 3x3 neighborhood columns.
                for (int neighborX = leftCellX; neighborX <= rightCellX; ++neighborX)
                {
                    // Computes flat 1D index of the neighbor cell.
                    const size_t neighborIndex = (size_t)neighborY * m_cellGridWidth + neighborX;

                    // Loops over the 9 orientation bins of the neighbor cell.
                    for (int bin = 0; bin < kOrientationBins; ++bin)
                    {
                        // Reads the raw (not yet normalized) orientation bin value of the neighbor cell.
                        const float binValue = channelFeaturePlanes[bin][neighborIndex];

                        // Adds squared bin energy to the 3x3 block norm.
                        neighborhoodEnergySquared += binValue * binValue;
                    }
                }
            }

            // Computes L2 normalization factor 1 / (sqrt(energy) + eps) for contrast invariance.
            const float normalizationFactor = 1.0f / (std::sqrt(neighborhoodEnergySquared) + kEpsilon);

            // Fetches the precomputed 2D Hann cosine weight at this cell.
            const float cosineWeight = m_spatialCosineWindow[cellIndex];

            // Accumulates post-truncation energy across the 9 bins for channel 9.
            float clippedOrientationEnergy = 0.0f;

            // Normalizes, clips at 0.2 (L2-Hys style truncation), and stores each of the 9 orientation bins.
            for (int bin = 0; bin < kOrientationBins; ++bin)
            {
                // Scales raw orientation bin by the 3x3 neighborhood L2 norm.
                float normalizedBin = channelFeaturePlanes[bin][cellIndex] * normalizationFactor;

                // Clamps peak bin response at 0.2 (Dalal-Triggs truncation) to suppress glare spikes.
                normalizedBin = std::min(normalizedBin, 0.2f);

                // Accumulates clipped energy squared for channel 9.
                clippedOrientationEnergy += normalizedBin * normalizedBin;

                // Stores the normalized bin un-windowed; the window is applied in pass 4 so that
                // neighbouring cells normalized later still read raw values in this pass.
                normalizedOrientationBins[(size_t)bin * totalCells + cellIndex] = normalizedBin;
            }

            // Writes Channel 9: overall normalized gradient texture energy weighted by Hann window.
            channelFeaturePlanes[kOrientationBins][cellIndex] = std::sqrt(clippedOrientationEnergy) * cosineWeight;

            // Computes zero-mean, unit-variance log-luma intensity for this cell.
            const float normalizedLuma = (cellMeanLogLuma[cellIndex] - globalLogLumaMean) * inverseLogLumaStdDev;

            // Writes Channel 10: normalized log-luma intensity weighted by Hann window.
            channelFeaturePlanes[kOrientationBins + 1][cellIndex] = normalizedLuma * cosineWeight;
        }
    }

    // 4. Copies the normalized orientation bins back and applies the 2D Hann window.
    for (int bin = 0; bin < kOrientationBins; ++bin)
    {
        // Loops over every cell of the grid.
        for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
        {
            // Writes the final windowed orientation feature value.
            channelFeaturePlanes[bin][cellIndex] =
                normalizedOrientationBins[(size_t)bin * totalCells + cellIndex] * m_spatialCosineWindow[cellIndex];
        }
    }
}

} // namespace vtracker
} // namespace cr
