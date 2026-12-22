// Prevents this header from being included multiple times in a single translation unit.
#pragma once

// Provides std::size_t for safe array indexing and buffer sizes.
#include <cstddef>

// Provides std::vector for contiguous dynamic arrays of feature planes and cosine weights.
#include <vector>

// Enters the root namespace for the vision/tracking library.
namespace cr
{

// Enters the visual tracker namespace where CorrelationCore and CvTracker live.
namespace vtracker
{

// Declares the multi-channel HOG + Luma feature extractor class used by KcfCore.
class KcfFeatures
{
    // Exposes constants and methods callable by KcfCore.
public:
    // Defines the 4x4 pixel cell side length; shrinks a 256x256 window down to a 64x64 FFT grid.
    static constexpr int kCellSizePixels = 4;

    // Sets 9 unsigned gradient orientation bins spanning 0 to 180 degrees (20 degrees per bin).
    static constexpr int kOrientationBins = 9;

    // Total feature channels per cell: 9 orientation bins + 1 gradient energy + 1 normalized log-luma = 11.
    static constexpr int kChannelCount = kOrientationBins + 2;

    // Precomputes cell grid dimensions and the 2D Hann cosine window scaled to the target bounding box.
    void configure(int windowWidth, int windowHeight,
                   // Target object width expressed in search-window pixel coordinates.
                   float objectWidthInWindowPixels,
                   // Target object height expressed in search-window pixel coordinates.
                   float objectHeightInWindowPixels);

    // Extracts 11 normalized feature channels from a row-major float luma window into channel-major planes.
    void extract(const std::vector<float> &lumaWindow,
                 // Output buffer resized to [kChannelCount][cellGridWidth * cellGridHeight].
                 std::vector<std::vector<float>> &channelFeaturePlanes) const;

    // Returns the downsampled horizontal cell count (e.g., 64 for a 256-pixel-wide search window).
    int cellGridWidth() const { return m_cellGridWidth; }

    // Returns the downsampled vertical cell count (e.g., 64 for a 256-pixel-tall search window).
    int cellGridHeight() const { return m_cellGridHeight; }

    // Returns a read-only reference to the precomputed 2D cosine window for peak attenuation compensation.
    const std::vector<float> &spatialCosineWindow() const { return m_spatialCosineWindow; }

    // Restricts internal dimensions and lookup buffers from external mutation.
private:
    // Stores the full input search window width in pixels (power of two, e.g., 256).
    int m_windowWidth{0};

    // Stores the full input search window height in pixels (power of two, e.g., 256).
    int m_windowHeight{0};

    // Stores the downsampled horizontal cell count (m_windowWidth / kCellSizePixels).
    int m_cellGridWidth{0};

    // Stores the downsampled vertical cell count (m_windowHeight / kCellSizePixels).
    int m_cellGridHeight{0};

    // Stores the 2D Hann cosine weights (size = m_cellGridWidth * m_cellGridHeight) to suppress boundary wrap-around.
    std::vector<float> m_spatialCosineWindow;
};

// Closes the vtracker namespace.
} // namespace vtracker

// Closes the cr namespace.
} // namespace cr
