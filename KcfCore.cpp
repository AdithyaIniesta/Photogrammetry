// Includes the KcfCore class declaration, member variables, and method signatures.
#include "KcfCore.h"

// Provides std::min, std::max, and std::fill for buffer initialization and clamping.
#include <algorithm>

// Provides std::exp, std::sqrt, std::fabs, std::lround, and M_PI for kernel and PSR math.
#include <cmath>

// Enters the root namespace for the vision/tracking library.
namespace cr {

// Enters the visual tracker namespace where KcfCore and CvTracker live.
namespace vtracker {

// Allocates all frequency-domain and spatial buffers for a power-of-two search window.
void KcfCore::init(int windowWidth, int windowHeight, FftBackend* fftBackend)
{
    // Stores the full input search window width in pixels (e.g., 256).
    m_windowWidth = windowWidth;

    // Stores the full input search window height in pixels (e.g., 256).
    m_windowHeight = windowHeight;

    // Stores the non-owning pointer to the shared 2D FFT engine (CpuFft or CudaFft).
    m_fftBackend = fftBackend;

    // Marks the filter as uninitialized until capture() trains the first model.
    m_initialized = false;

    // Marks the capture-time snapshot as empty until capture() populates it.
    m_hasSnapshot = false;

    // Computes downsampled horizontal cell count (windowWidth / 4, clamped to >= 1).
    m_cellGridWidth = std::max(1, windowWidth / KcfFeatures::kCellSizePixels);

    // Computes downsampled vertical cell count (windowHeight / 4, clamped to >= 1).
    m_cellGridHeight = std::max(1, windowHeight / KcfFeatures::kCellSizePixels);

    // Computes total number of cells in the downsampled 2D FFT grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Computes total pixel count in the full search window (e.g., 256 * 256 = 65536).
    const size_t totalWindowPixels = (size_t)windowWidth * (size_t)windowHeight;

    // Allocates and zeroes the 2D FFT buffer for the desired Gaussian output G_hat.
    m_desiredOutputSpectrum.assign(totalCells, ComplexFloat(0.0f, 0.0f));

    // Allocates and zeroes the adaptive dual classifier weights alpha_hat.
    m_adaptiveAlphaSpectrum.assign(totalCells, ComplexFloat(0.0f, 0.0f));

    // Allocates and zeroes the frozen capture-time snapshot of dual weights alpha_hat.
    m_snapshotAlphaSpectrum.assign(totalCells, ComplexFloat(0.0f, 0.0f));

    // Resizes the adaptive template spectrum container to hold all 11 feature channels.
    m_adaptiveTemplateSpectrum.resize(KcfFeatures::kChannelCount);

    // Resizes the snapshot template spectrum container to hold all 11 feature channels.
    m_snapshotTemplateSpectrum.resize(KcfFeatures::kChannelCount);

    // Resizes the candidate window spectrum scratch container to hold all 11 feature channels.
    m_scratchCandidateSpectrum.resize(KcfFeatures::kChannelCount);

    // Preallocates contiguous complex FFT buffers for each of the 11 feature channels.
    for (int channelIndex = 0; channelIndex < KcfFeatures::kChannelCount; ++channelIndex)
    {
        // Zero-initializes the adaptive template spectrum for this feature channel.
        m_adaptiveTemplateSpectrum[channelIndex].assign(totalCells, ComplexFloat(0.0f, 0.0f));

        // Zero-initializes the snapshot template spectrum for this feature channel.
        m_snapshotTemplateSpectrum[channelIndex].assign(totalCells, ComplexFloat(0.0f, 0.0f));

        // Zero-initializes the candidate spectrum scratch plane for this feature channel.
        m_scratchCandidateSpectrum[channelIndex].assign(totalCells, ComplexFloat(0.0f, 0.0f));
    }

    // Allocates and zeroes the reusable Gaussian kernel spectrum buffer k_hat^{xz}.
    m_scratchKernelSpectrum.assign(totalCells, ComplexFloat(0.0f, 0.0f));

    // Allocates and zeroes the reusable complex work buffer for 2D inverse FFTs.
    m_scratchComplexWorkBuffer.assign(totalCells, ComplexFloat(0.0f, 0.0f));

    // Allocates and zeroes the spatial response surface on the downsampled cell grid.
    m_cellResponseSurface.assign(totalCells, 0.0f);

    // Allocates and zeroes the full-resolution upsampled response surface for visualization.
    m_upsampledResponseSurface.assign(totalWindowPixels, 0.0f);

    // Allocates and zeroes the exponential running-average raw luma window buffer.
    m_referenceWindow.assign(totalWindowPixels, 0.0f);

    // Configures default 72x72 target geometry (Gaussian label, PSR exclusion, and cosine window).
    setObjectSize(72.0f, 72.0f);
}

// Configures target bounding-box dimensions in window pixels (updates cosine window, Gaussian label, and PSR exclusion zone).
void KcfCore::setObjectSize(float objectWidthInWindowPixels,
                            // Target bounding-box height expressed in search-window pixel coordinates.
                            float objectHeightInWindowPixels)
{
    // Recomputes the 2D Hann cosine window on the cell grid tailored to the new object dimensions.
    m_featureExtractor.configure(m_windowWidth, m_windowHeight,
                                 objectWidthInWindowPixels,
                                 objectHeightInWindowPixels);

    // Converts the target object's pixel width into downsampled cell units (dividing by 4).
    const float objectWidthInCells =
        objectWidthInWindowPixels / (float)KcfFeatures::kCellSizePixels;

    // Converts the target object's pixel height into downsampled cell units (dividing by 4).
    const float objectHeightInCells =
        objectHeightInWindowPixels / (float)KcfFeatures::kCellSizePixels;

    // Computes horizontal Gaussian label standard deviation in cells (~1/8 of object width, floored at 1.0 cell).
    const float sigmaCellsX = std::max(1.0f, objectWidthInCells * 0.125f);

    // Computes vertical Gaussian label standard deviation in cells (~1/8 of object height, floored at 1.0 cell).
    const float sigmaCellsY = std::max(1.0f, objectHeightInCells * 0.125f);

    // Builds the 2D Gaussian regression target on the cell grid and transforms it into m_desiredOutputSpectrum.
    buildGaussianDesiredOutput(sigmaCellsX, sigmaCellsY);

    // Sets horizontal PSR sidelobe exclusion half-width (~2.5 sigma covers ~99% of the main lobe energy).
    m_psrExclusionHalfWidthCells =
        std::min(m_cellGridWidth / 4, std::max(2, (int)std::lround(2.5f * sigmaCellsX)));

    // Sets vertical PSR sidelobe exclusion half-height (~2.5 sigma covers ~99% of the main lobe energy).
    m_psrExclusionHalfHeightCells =
        std::min(m_cellGridHeight / 4, std::max(2, (int)std::lround(2.5f * sigmaCellsY)));
}

// Generates the 2D Gaussian regression target centered on the cell grid and transforms it to the frequency domain.
void KcfCore::buildGaussianDesiredOutput(float sigmaCellsX, float sigmaCellsY)
{
    // Computes the horizontal center index of the cell grid (matching CorrelationCore's peak convention).
    const int centerCellX = m_cellGridWidth / 2;

    // Computes the vertical center index of the cell grid.
    const int centerCellY = m_cellGridHeight / 2;

    // Loops over every row of the downsampled cell grid.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Loops over every column of the downsampled cell grid.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Computes horizontal offset from the grid center normalized by horizontal Gaussian sigma.
            const float normalizedOffsetX = (float)(cellX - centerCellX) / sigmaCellsX;

            // Computes vertical offset from the grid center normalized by vertical Gaussian sigma.
            const float normalizedOffsetY = (float)(cellY - centerCellY) / sigmaCellsY;

            // Evaluates the 2D unnormalized Gaussian peak label exp(-0.5 * (dx^2 + dy^2)) in.
            const float gaussianValue =
                std::exp(-0.5f * (normalizedOffsetX * normalizedOffsetX +
                                  normalizedOffsetY * normalizedOffsetY));

            // Stores the real-valued Gaussian label with zero imaginary component at this cell.
            m_desiredOutputSpectrum[(size_t)cellY * m_cellGridWidth + cellX] =
                ComplexFloat(gaussianValue, 0.0f);
        }
    }

    // Transforms the spatial 2D Gaussian label in-place into its frequency spectrum G_hat.
    m_fftBackend->fft2d(m_desiredOutputSpectrum.data(),
                        m_cellGridWidth, m_cellGridHeight, false);
}

// Transforms all 11 spatial feature channels into the 2D frequency domain and sums their squared L2 norm.
void KcfCore::transformFeaturesToFrequencyDomain(
    // Input spatial feature planes [11][cellGridWidth * cellGridHeight] already weighted by the Hann window.
    const std::vector<std::vector<float>>& spatialFeaturePlanes,
    // Output complex frequency-domain planes [11][cellGridWidth * cellGridHeight].
    std::vector<std::vector<ComplexFloat>>& frequencyFeaturePlanes,
    // Output scalar receiving total squared L2 norm ||x||^2 across all cells and channels.
    float& outSquaredNorm) const
{
    // Computes total number of spatial cells per feature channel (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Accumulates squared feature energy in double precision to prevent floating-point drift.
    double squaredNormAccumulator = 0.0;

    // Loops over each of the 11 HOG + Luma feature channels.
    for (int channelIndex = 0; channelIndex < KcfFeatures::kChannelCount; ++channelIndex)
    {
        // Binds a read-only reference to the current channel's spatial cell grid.
        const std::vector<float>& spatialPlane = spatialFeaturePlanes[channelIndex];

        // Binds a mutable reference to the destination complex FFT plane for this channel.
        std::vector<ComplexFloat>& frequencyPlane = frequencyFeaturePlanes[channelIndex];

        // Ensures the destination complex vector matches the exact cell grid size.
        frequencyPlane.resize(totalCells);

        // Copies real spatial features into complex numbers and accumulates squared L2 norm.
        for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
        {
            // Reads the windowed spatial feature value at this cell.
            const float featureValue = spatialPlane[cellIndex];

            // Accumulates featureValue^2 into ||x||^2 (used later in the RBF kernel distance).
            squaredNormAccumulator += (double)featureValue * (double)featureValue;

            // Packs the real feature value into a complex float with zero imaginary part.
            frequencyPlane[cellIndex] = ComplexFloat(featureValue, 0.0f);
        }

        // Runs an in-place forward 2D FFT on this channel plane (false = forward transform).
        m_fftBackend->fft2d(frequencyPlane.data(),
                            m_cellGridWidth, m_cellGridHeight, false);
    }

    // Casts the accumulated double-precision squared norm back to single-precision float.
    outSquaredNorm = (float)squaredNormAccumulator;
}

// Evaluates the RBF Gaussian kernel k^{xz} in the frequency domain across all 11 feature channels.
void KcfCore::computeGaussianKernelSpectrum(
    // First multi-channel feature spectrum X_hat (e.g., learned template).
    const std::vector<std::vector<ComplexFloat>>& firstFrequencyPlanes,
    // Total squared L2 norm ||x||^2 of the first spatial feature tensor.
    float firstSquaredNorm,
    // Second multi-channel feature spectrum Z_hat (e.g., candidate window or X_hat for autocorrelation).
    const std::vector<std::vector<ComplexFloat>>& secondFrequencyPlanes,
    // Total squared L2 norm ||z||^2 of the second spatial feature tensor.
    float secondSquaredNorm,
    // Output complex frequency spectrum k_hat^{xz} (size = m_cellGridWidth * m_cellGridHeight).
    std::vector<ComplexFloat>& outKernelSpectrum) const
{
    // Computes total number of cells in the downsampled 2D grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Zeroes the complex work buffer before accumulating cross-power spectra across channels.
    std::fill(m_scratchComplexWorkBuffer.begin(),
              m_scratchComplexWorkBuffer.end(),
              ComplexFloat(0.0f, 0.0f));

    // Sums element-wise cross-power spectrum S_xz = sum_c (X_hat_c * conj(Z_hat_c)) over all 11 channels.
    for (int channelIndex = 0; channelIndex < KcfFeatures::kChannelCount; ++channelIndex)
    {
        // Binds a read-only reference to channel c of the first spectrum.
        const std::vector<ComplexFloat>& firstPlane = firstFrequencyPlanes[channelIndex];

        // Binds a read-only reference to channel c of the second spectrum.
        const std::vector<ComplexFloat>& secondPlane = secondFrequencyPlanes[channelIndex];

        // Accumulates complex conjugate product at every frequency bin.
        for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
        {
            // Multiplies X_hat_c[k] by conj(Z_hat_c[k]) and adds to the cross-channel sum.
            m_scratchComplexWorkBuffer[cellIndex] +=
                firstPlane[cellIndex] * std::conj(secondPlane[cellIndex]);
        }
    }

    // Runs an in-place inverse 2D FFT to obtain spatial circular cross-correlation (normalized by 1 / totalCells).
    m_fftBackend->fft2d(m_scratchComplexWorkBuffer.data(),
                        m_cellGridWidth, m_cellGridHeight, true);

    // Converts totalCells to float to undo FftBackend's 1 / (gridW * gridH) inverse normalization.
    const float totalCellsFloat = (float)totalCells;

    // Computes total scalar feature elements (N_cells * C) for Henriques et al. kernel normalization.
    const float featureElementCount =
        (float)(totalCells * (size_t)KcfFeatures::kChannelCount);

    // Precomputes -1 / sigma^2 exponent multiplier for the Gaussian RBF kernel.
    const float inverseKernelBandwidth =
        -1.0f / (m_gaussianKernelSigma * m_gaussianKernelSigma);

    // Precomputes ||x||^2 + ||z||^2 outside the per-cell loop.
    const float combinedSquaredNorm = firstSquaredNorm + secondSquaredNorm;

    // Ensures the output kernel spectrum vector is sized to totalCells.
    outKernelSpectrum.resize(totalCells);

    // Evaluates spatial Gaussian kernel k^{xz}[n] = exp(-1/sigma^2 * max(0, (||x||^2 + ||z||^2 - 2*(x^T z)[n]) / (N*C))).
    for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
    {
        // Recovers the unnormalized spatial circular cross-correlation (x^T z)[n] at cyclic shift n.
        const float spatialInnerProduct =
            m_scratchComplexWorkBuffer[cellIndex].real() * totalCellsFloat;

        // Computes normalized squared Euclidean distance clamped at >= 0 to prevent NaN/overflow from float rounding.
        const float squaredEuclideanDistance =
            std::max(0.0f, (combinedSquaredNorm - 2.0f * spatialInnerProduct) /
                           featureElementCount);

        // Evaluates the RBF Gaussian kernel similarity value in (0, 1].
        const float kernelResponse =
            std::exp(inverseKernelBandwidth * squaredEuclideanDistance);

        // Stores the real-valued spatial kernel response with zero imaginary component.
        outKernelSpectrum[cellIndex] = ComplexFloat(kernelResponse, 0.0f);
    }

    // Transforms the spatial Gaussian kernel correlation in-place into its frequency spectrum k_hat^{xz}.
    m_fftBackend->fft2d(outKernelSpectrum.data(),
                        m_cellGridWidth, m_cellGridHeight, false);
}

// Trains the dual-space KCF ridge regression classifier on the captured window and saves a snapshot.
void KcfCore::capture(const std::vector<float>& lumaWindow)
{
    // Extracts 11-channel HOG + Luma features from the captured search window into m_scratchSpatialFeatures.
    m_featureExtractor.extract(lumaWindow, m_scratchSpatialFeatures);

    // Transforms the 11 spatial feature planes into m_adaptiveTemplateSpectrum and computes ||x||^2.
    transformFeaturesToFrequencyDomain(m_scratchSpatialFeatures,
                                       m_adaptiveTemplateSpectrum,
                                       m_adaptiveTemplateSquaredNorm);

    // Evaluates the kernel autocorrelation spectrum k_hat^{xx} of the captured target template.
    computeGaussianKernelSpectrum(m_adaptiveTemplateSpectrum,
                                  m_adaptiveTemplateSquaredNorm,
                                  m_adaptiveTemplateSpectrum,
                                  m_adaptiveTemplateSquaredNorm,
                                  m_scratchKernelSpectrum);

    // Computes total number of cells in the downsampled 2D grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Wraps the real-valued ridge regularization lambda into a complex scalar for frequency-domain division.
    const ComplexFloat regularizationComplex(m_regularizationLambda, 0.0f);

    // Solves closed-form dual ridge regression: alpha_hat = G_hat / (k_hat^{xx} + lambda).
    for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
    {
        // Divides the desired Gaussian label spectrum by the regularized autocorrelation spectrum at bin cellIndex.
        m_adaptiveAlphaSpectrum[cellIndex] =
            m_desiredOutputSpectrum[cellIndex] /
            (m_scratchKernelSpectrum[cellIndex] + regularizationComplex);
    }

    // Computes total pixel count in the full search window (e.g., 256 * 256 = 65536).
    const size_t totalWindowPixels = (size_t)m_windowWidth * (size_t)m_windowHeight;

    // Copies the raw captured luma window into m_referenceWindow for visualization and object masking.
    for (size_t pixelIndex = 0; pixelIndex < totalWindowPixels; ++pixelIndex)
        m_referenceWindow[pixelIndex] = lumaWindow[pixelIndex];

    // Saves a frozen snapshot of the trained dual weights alpha_hat for LOST-mode re-detection.
    m_snapshotAlphaSpectrum = m_adaptiveAlphaSpectrum;

    // Saves a frozen snapshot of the 11-channel appearance template spectra X_hat.
    m_snapshotTemplateSpectrum = m_adaptiveTemplateSpectrum;

    // Saves a frozen snapshot of the template squared L2 norm ||x||^2.
    m_snapshotTemplateSquaredNorm = m_adaptiveTemplateSquaredNorm;

    // Marks the capture-time snapshot as valid so detectBest() and restoreSnapshot() can use it.
    m_hasSnapshot = true;

    // Marks the KCF core as initialized and ready for detect() and update() calls.
    m_initialized = true;
}

// Correlates a candidate search window against the adaptive KCF model and returns displacement and confidence.
KcfCore::Result KcfCore::detect(const std::vector<float>& lumaWindow)
{
    // Initializes a zeroed Result struct (dx=0, dy=0, peak=0, psr=0, prob=0, attn=1, snapshot=false).
    Result detectionResult;

    // Guards against detect() being called before capture() has trained the KCF model.
    if (!m_initialized)
        return detectionResult;

    // Holds the total squared L2 norm ||z||^2 of the candidate window's spatial feature tensor.
    float candidateSquaredNorm = 0.0f;

    // Extracts 11-channel HOG + Luma features from the candidate search window into m_scratchSpatialFeatures.
    m_featureExtractor.extract(lumaWindow, m_scratchSpatialFeatures);

    // Transforms the 11 spatial feature planes into m_scratchCandidateSpectrum and computes ||z||^2.
    transformFeaturesToFrequencyDomain(m_scratchSpatialFeatures,
                                       m_scratchCandidateSpectrum,
                                       candidateSquaredNorm);

    // Evaluates the RBF kernel correlation against the adaptive dual model and returns peak, PSR, and prob.
    return evaluateResponseAgainstModel(m_adaptiveAlphaSpectrum,
                                        m_adaptiveTemplateSpectrum,
                                        m_adaptiveTemplateSquaredNorm,
                                        m_scratchCandidateSpectrum,
                                        candidateSquaredNorm);
}

// Correlates a candidate search window against both the adaptive model and capture snapshot, returning the stronger match.
KcfCore::Result KcfCore::detectBest(const std::vector<float>& lumaWindow)
{
    // Initializes a zeroed Result struct returned if the tracker is not yet initialized.
    Result bestResult;

    // Guards against detectBest() being called before capture() has trained a model.
    if (!m_initialized)
        return bestResult;

    // Holds the total squared L2 norm ||z||^2 of the candidate window's spatial feature tensor.
    float candidateSquaredNorm = 0.0f;

    // Extracts 11-channel HOG + Luma features from the candidate search window once (shared by both models).
    m_featureExtractor.extract(lumaWindow, m_scratchSpatialFeatures);

    // Transforms the 11 spatial feature planes into m_scratchCandidateSpectrum and computes ||z||^2.
    transformFeaturesToFrequencyDomain(m_scratchSpatialFeatures,
                                       m_scratchCandidateSpectrum,
                                       candidateSquaredNorm);

    // Evaluates the candidate window against the adaptive (online-updated) KCF model first.
    bestResult = evaluateResponseAgainstModel(m_adaptiveAlphaSpectrum,
                                              m_adaptiveTemplateSpectrum,
                                              m_adaptiveTemplateSquaredNorm,
                                              m_scratchCandidateSpectrum,
                                              candidateSquaredNorm);

    // Checks whether a frozen capture-time snapshot is available for LOST-mode recovery.
    if (m_hasSnapshot)
    {
        // Reuses the already-computed candidate FFT to evaluate against the uncorrupted capture-time snapshot.
        Result snapshotResult = evaluateResponseAgainstModel(
            m_snapshotAlphaSpectrum,
            m_snapshotTemplateSpectrum,
            m_snapshotTemplateSquaredNorm,
            m_scratchCandidateSpectrum,
            candidateSquaredNorm);

        // Flags that this candidate result came from the capture snapshot so CvTracker knows to call restoreSnapshot().
        snapshotResult.snapshot = true;

        // Picks the snapshot match whenever its attenuation-compensated detection probability beats the adaptive model.
        if (snapshotResult.prob > bestResult.prob)
            bestResult = snapshotResult;
    }

    // Returns whichever model (adaptive or capture snapshot) yielded the higher detection probability.
    return bestResult;
}

// Evaluates spatial response f(z) = F^{-1}(alpha_hat * k_hat^{xz}), PSR, probability, and subpixel displacement.
KcfCore::Result KcfCore::evaluateResponseAgainstModel(
    // Frequency-domain dual classifier weights alpha_hat (adaptive or snapshot).
    const std::vector<ComplexFloat>& dualAlphaSpectrum,
    // Frequency-domain learned appearance template planes X_hat (adaptive or snapshot).
    const std::vector<std::vector<ComplexFloat>>& modelTemplateSpectrum,
    // Precomputed squared L2 norm ||x||^2 of the model template.
    float modelSquaredNorm,
    // Frequency-domain candidate feature planes Z_hat for the current search window.
    const std::vector<std::vector<ComplexFloat>>& candidateSpectrum,
    // Precomputed squared L2 norm ||z||^2 of the candidate window.
    float candidateSquaredNorm)
{
    // Initializes the output Result struct to hold displacement, peak, PSR, and confidence.
    Result result;

    // Computes total number of cells in the downsampled 2D grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Computes the Gaussian RBF cross-kernel spectrum k_hat^{xz} between model template and candidate.
    computeGaussianKernelSpectrum(modelTemplateSpectrum,
                                  modelSquaredNorm,
                                  candidateSpectrum,
                                  candidateSquaredNorm,
                                  m_scratchKernelSpectrum);

    // Multiplies dual weights by kernel spectrum in frequency domain: f_hat = alpha_hat * k_hat^{xz}.
    for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
    {
        // Performs element-wise complex multiplication at frequency bin cellIndex.
        m_scratchComplexWorkBuffer[cellIndex] =
            dualAlphaSpectrum[cellIndex] * m_scratchKernelSpectrum[cellIndex];
    }

    // Transforms f_hat back to the spatial cell grid via in-place 2D inverse FFT.
    m_fftBackend->fft2d(m_scratchComplexWorkBuffer.data(),
                        m_cellGridWidth, m_cellGridHeight, true);

    // Tracks the maximum correlation response value found on the cell grid.
    float peakValue = -1e30f;

    // Stores the integer horizontal cell coordinate of the response peak.
    int peakCellX = 0;

    // Stores the integer vertical cell coordinate of the response peak.
    int peakCellY = 0;

    // Scans the spatial response surface to copy real values and find the global peak cell.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Loops over every cell column in row cellY.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Computes flat 1D array offset for cell (cellX, cellY).
            const size_t cellIndex = (size_t)cellY * m_cellGridWidth + cellX;

            // Extracts the real part of the inverse FFT output as the spatial correlation score.
            const float responseValue = m_scratchComplexWorkBuffer[cellIndex].real();

            // Stores the response value into the persistent cell-grid response buffer.
            m_cellResponseSurface[cellIndex] = responseValue;

            // Updates peak value and coordinates if this cell exceeds the current maximum.
            if (responseValue > peakValue)
            {
                // Records new highest response score.
                peakValue = responseValue;

                // Records horizontal cell index of the new peak.
                peakCellX = cellX;

                // Records vertical cell index of the new peak.
                peakCellY = cellY;
            }
        }
    }

    // Upsamples the cell-grid response surface to full window resolution for CvTracker::getImage(2, ...).
    for (int pixelY = 0; pixelY < m_windowHeight; ++pixelY)
    {
        // Maps window pixel row to its corresponding cell row (clamped to valid grid bounds).
        const int cellY = std::min(pixelY / KcfFeatures::kCellSizePixels, m_cellGridHeight - 1);

        // Loops over every pixel column in row pixelY.
        for (int pixelX = 0; pixelX < m_windowWidth; ++pixelX)
        {
            // Maps window pixel column to its corresponding cell column (clamped to valid grid bounds).
            const int cellX = std::min(pixelX / KcfFeatures::kCellSizePixels, m_cellGridWidth - 1);

            // Copies the cell response value into the full-resolution visualization surface.
            m_upsampledResponseSurface[(size_t)pixelY * m_windowWidth + pixelX] =
                m_cellResponseSurface[(size_t)cellY * m_cellGridWidth + cellX];
        }
    }

    // Accumulates the sum of response values outside the peak's main lobe for PSR mean.
    double sidelobeMean = 0.0;

    // Counts how many cells lie in the sidelobe region outside the exclusion box.
    int sidelobeCellCount = 0;

    // First pass over cell grid to compute sidelobe mean excluding the main lobe around (peakCellX, peakCellY).
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Loops over every cell column in row cellY.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Skips cells inside the main-lobe exclusion rectangle around the peak.
            if (std::abs(cellX - peakCellX) <= m_psrExclusionHalfWidthCells &&
                std::abs(cellY - peakCellY) <= m_psrExclusionHalfHeightCells)
                continue;

            // Adds sidelobe cell response to the running mean sum.
            sidelobeMean += m_cellResponseSurface[(size_t)cellY * m_cellGridWidth + cellX];

            // Increments the count of valid sidelobe cells.
            ++sidelobeCellCount;
        }
    }

    // Divides accumulated sidelobe sum by sidelobe cell count (guarded against zero count).
    sidelobeMean /= (double)std::max(sidelobeCellCount, 1);

    // Accumulates squared deviations from sidelobeMean to compute sidelobe standard deviation.
    double sidelobeVariance = 0.0;

    // Second pass over cell grid to compute sidelobe variance.
    for (int cellY = 0; cellY < m_cellGridHeight; ++cellY)
    {
        // Loops over every cell column in row cellY.
        for (int cellX = 0; cellX < m_cellGridWidth; ++cellX)
        {
            // Skips cells inside the main-lobe exclusion rectangle around the peak.
            if (std::abs(cellX - peakCellX) <= m_psrExclusionHalfWidthCells &&
                std::abs(cellY - peakCellY) <= m_psrExclusionHalfHeightCells)
                continue;

            // Computes deviation of this sidelobe cell from sidelobeMean.
            const double difference =
                m_cellResponseSurface[(size_t)cellY * m_cellGridWidth + cellX] - sidelobeMean;

            // Accumulates squared deviation into sidelobeVariance.
            sidelobeVariance += difference * difference;
        }
    }

    // Computes sidelobe standard deviation across all non-excluded cells.
    const float sidelobeStdDev =
        (float)std::sqrt(sidelobeVariance / (double)std::max(sidelobeCellCount, 1));

    // Computes Peak-to-Sidelobe Ratio: (peak - mean) / (std + eps).
    result.psr = (peakValue - (float)sidelobeMean) / (sidelobeStdDev + 1e-6f);

    // Stores the raw uncompensated peak correlation response.
    result.peak = peakValue;

    // Fetches the precomputed 2D spatial Hann cosine window from the feature extractor.
    const std::vector<float>& cosineWindow = m_featureExtractor.spatialCosineWindow();

    // Looks up the cosine window attenuation factor at the detected peak cell.
    const float rawAttenuation =
        cosineWindow[(size_t)peakCellY * m_cellGridWidth + peakCellX];

    // Clamps peak cosine attenuation into [0.0, 1.0].
    result.attn = std::min(std::max(rawAttenuation, 0.0f), 1.0f);

    // Initializes attenuation-compensated peak equal to the raw peak.
    float effectivePeak = peakValue;

    // Compensates clearly-present peaks (>= 0.08) for known cosine attenuation so off-center detections score fairly.
    if (peakValue >= 0.08f)
        effectivePeak = peakValue / std::max(result.attn, 0.15f);

    // Maps compensated peak strength into [0, 1] confidence component (matching CorrelationCore scaling).
    const float peakScoreTerm = std::min(std::max(effectivePeak * 1.6f, 0.0f), 1.0f);

    // Maps PSR sharpness into [0, 1] confidence component (PSR <= 2 -> 0, PSR >= 12 -> 1).
    const float psrScoreTerm = std::min(std::max((result.psr - 2.0f) / 10.0f, 0.0f), 1.0f);

    // Combines peak magnitude and peak sharpness into overall detection probability [0..1].
    result.prob = peakScoreTerm * psrScoreTerm;

    // Initializes subpixel horizontal peak coordinate at the integer peak cell index.
    float refinedCellX = (float)peakCellX;

    // Initializes subpixel vertical peak coordinate at the integer peak cell index.
    float refinedCellY = (float)peakCellY;

    // Performs 1D parabolic interpolation along X if peakCellX is strictly inside grid boundaries.
    if (peakCellX > 0 && peakCellX < m_cellGridWidth - 1)
    {
        // Reads response score of the cell immediately to the left of the peak.
        const float leftResponse =
            m_cellResponseSurface[(size_t)peakCellY * m_cellGridWidth + (peakCellX - 1)];

        // Reads response score of the cell immediately to the right of the peak.
        const float rightResponse =
            m_cellResponseSurface[(size_t)peakCellY * m_cellGridWidth + (peakCellX + 1)];

        // Computes second derivative (curvature) denominator of the fitted parabola.
        const float denominator = leftResponse - 2.0f * peakValue + rightResponse;

        // Applies subpixel parabolic vertex offset if curvature is non-degenerate.
        if (std::fabs(denominator) > 1e-9f)
            refinedCellX += 0.5f * (leftResponse - rightResponse) / denominator;
    }

    // Performs 1D parabolic interpolation along Y if peakCellY is strictly inside grid boundaries.
if (peakCellY > 0 && peakCellY < m_cellGridHeight - 1)
 { 
// Reads response score of the cell immediately above the peak. 
const float topResponse = 
m_cellResponseSurface[(size_t)(peakCellY - 1) * m_cellGridWidth + peakCellX];
// Reads response score of the cell immediately below the peak. 
const float bottomResponse = 
m_cellResponseSurface[(size_t)(peakCellY + 1) * m_cellGridWidth + peakCellX];
// Computes second derivative (curvature) denominator of the fitted parabola. 
const float denominator = topResponse - 2.0f * peakValue + bottomResponse;
// Applies subpixel parabolic vertex offset if curvature is non-degenerate.
if (std::fabs(denominator) > 1e-9f)
refinedCellY += 0.5f * (topResponse - bottomResponse) / denominator;
}
// Computes horizontal displacement from the cell grid center in cell units.
const float cellDisplacementX = refinedCellX - (float)(m_cellGridWidth / 2);
// Computes vertical displacement from the cell grid center in cell units.
const float cellDisplacementY = refinedCellY - (float)(m_cellGridHeight / 2);
// Scales horizontal cell displacement back into search-window pixel units (multiplying by 4).
result.dx = cellDisplacementX * (float)KcfFeatures::kCellSizePixels;
// Scales vertical cell displacement back into search-window pixel units (multiplying by 4).
result.dy = cellDisplacementY * (float)KcfFeatures::kCellSizePixels;
// Returns the completed KCF detection result to CvTracker.
return result;
}

// Linearly interpolates the dual classifier weights (alpha_hat) and 11-channel appearance template spectra with learningRate.
void KcfCore::update(const std::vector<float>& lumaWindow, float learningRate)
{
    // Skips update if the tracker is uninitialized or if the confidence-weighted learning rate is zero.
    if (!m_initialized || learningRate <= 0.0f)
        return;

    // Holds the total squared L2 norm ||x_new||^2 of the newly aligned search window.
    float newSampleSquaredNorm = 0.0f;

    // Extracts 11-channel HOG + Luma features from the newly centered search window.
    m_featureExtractor.extract(lumaWindow, m_scratchSpatialFeatures);

    // Transforms the 11 spatial feature planes into m_scratchCandidateSpectrum and computes ||x_new||^2.
    transformFeaturesToFrequencyDomain(m_scratchSpatialFeatures,
                                       m_scratchCandidateSpectrum,
                                       newSampleSquaredNorm);

    // Evaluates the kernel autocorrelation spectrum k_hat^{xx} of the new target sample.
    computeGaussianKernelSpectrum(m_scratchCandidateSpectrum,
                                  newSampleSquaredNorm,
                                  m_scratchCandidateSpectrum,
                                  newSampleSquaredNorm,
                                  m_scratchKernelSpectrum);

    // Computes total number of cells in the downsampled 2D grid (e.g., 64 * 64 = 4096).
    const size_t totalCells = (size_t)m_cellGridWidth * (size_t)m_cellGridHeight;

    // Computes retention weight (1 - eta) for exponential moving average updates.
    const float retentionFactor = 1.0f - learningRate;

    // Wraps ridge regularization lambda into a complex scalar for frequency-domain division.
    const ComplexFloat regularizationComplex(m_regularizationLambda, 0.0f);

    // Solves new dual weights and linearly blends into m_adaptiveAlphaSpectrum: alpha = (1 - eta)*alpha + eta*alpha_new.
    for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
    {
        // Computes the closed-form dual classifier weight for the current frame at frequency bin cellIndex.
        const ComplexFloat newAlphaValue =
            m_desiredOutputSpectrum[cellIndex] /
            (m_scratchKernelSpectrum[cellIndex] + regularizationComplex);

        // Blends the new dual weight into the running adaptive dual classifier spectrum.
        m_adaptiveAlphaSpectrum[cellIndex] =
            retentionFactor * m_adaptiveAlphaSpectrum[cellIndex] +
            learningRate * newAlphaValue;
    }

    // Linearly blends each of the 11 channel spectra into the learned appearance template X_hat.
    for (int channelIndex = 0; channelIndex < KcfFeatures::kChannelCount; ++channelIndex)
    {
        // Binds a mutable reference to channel c of the adaptive template spectrum.
        std::vector<ComplexFloat>& modelPlane = m_adaptiveTemplateSpectrum[channelIndex];

        // Binds a read-only reference to channel c of the current frame's feature spectrum.
        const std::vector<ComplexFloat>& samplePlane = m_scratchCandidateSpectrum[channelIndex];

        // Updates every frequency bin in channel c via exponential moving average.
        for (size_t cellIndex = 0; cellIndex < totalCells; ++cellIndex)
        {
            // Blends the current sample's frequency coefficient into the stored template spectrum.
            modelPlane[cellIndex] =
                retentionFactor * modelPlane[cellIndex] +
                learningRate * samplePlane[cellIndex];
        }
    }

    // Updates the running template squared L2 norm ||x||^2 to stay consistent with m_adaptiveTemplateSpectrum.
    m_adaptiveTemplateSquaredNorm =
        retentionFactor * m_adaptiveTemplateSquaredNorm +
        learningRate * newSampleSquaredNorm;

    // Computes total pixel count in the full search window (e.g., 256 * 256 = 65536).
    const size_t totalWindowPixels = (size_t)m_windowWidth * (size_t)m_windowHeight;

    // Updates the exponential running-average raw luma window for visualization and foreground masking.
    for (size_t pixelIndex = 0; pixelIndex < totalWindowPixels; ++pixelIndex)
    {
        // Blends the current frame's raw luma pixel into m_referenceWindow.
        m_referenceWindow[pixelIndex] =
            retentionFactor * m_referenceWindow[pixelIndex] +
            learningRate * lumaWindow[pixelIndex];
    }
}

// Restores the adaptive dual weights and 11-channel template spectra from the capture-time snapshot.
void KcfCore::restoreSnapshot()
{
    // Guards against restoring if capture() has not yet created a valid snapshot.
    if (!m_hasSnapshot)
        return;

    // Overwrites the decayed adaptive dual weights alpha_hat with the capture-time weights.
    m_adaptiveAlphaSpectrum = m_snapshotAlphaSpectrum;

    // Overwrites the decayed 11-channel appearance template spectra X_hat with the capture-time spectra.
    m_adaptiveTemplateSpectrum = m_snapshotTemplateSpectrum;

    // Overwrites the adaptive template squared L2 norm ||x||^2 with the capture-time squared norm.
    m_adaptiveTemplateSquaredNorm = m_snapshotTemplateSquaredNorm;
}

// Estimates a binary foreground mask (0 or 255) from window border statistics for auto-size/position estimation.
void KcfCore::objectMask(std::vector<uint8_t>& foregroundMask) const
{
    // Computes total pixel count in the full search window (e.g., 256 * 256 = 65536).
    const size_t totalWindowPixels = (size_t)m_windowWidth * (size_t)m_windowHeight;

    // Resizes and zeroes the output foreground mask buffer.
    foregroundMask.assign(totalWindowPixels, 0);

    // Guards against estimating a mask before capture() has populated m_referenceWindow.
    if (!m_initialized)
        return;

    // Defines horizontal background border band thickness as 10% of search window width (at least 2 px).
    const int borderWidth = std::max(2, m_windowWidth / 10);

    // Defines vertical background border band thickness as 10% of search window height (at least 2 px).
    const int borderHeight = std::max(2, m_windowHeight / 10);

    // Accumulates background luma intensity sum across the outer 10% border frame.
    double borderMean = 0.0;

    // Counts how many pixels belong to the outer background border band.
    int borderPixelCount = 0;

    // First pass over window pixels to compute the background border mean intensity.
    for (int pixelY = 0; pixelY < m_windowHeight; ++pixelY)
    {
        // Loops over every pixel column in row pixelY.
        for (int pixelX = 0; pixelX < m_windowWidth; ++pixelX)
        {
            // Skips interior pixels so only the outer 10% border band contributes to background stats.
            if (pixelX >= borderWidth && pixelX < m_windowWidth - borderWidth &&
                pixelY >= borderHeight && pixelY < m_windowHeight - borderHeight)
                continue;

            // Adds border pixel luma from the running-average reference window.
            borderMean += m_referenceWindow[(size_t)pixelY * m_windowWidth + pixelX];

            // Increments the border pixel counter.
            ++borderPixelCount;
        }
    }

    // Divides accumulated border intensity sum by border pixel count (guarded against zero count).
    borderMean /= (double)std::max(borderPixelCount, 1);

    // Accumulates squared intensity deviations from borderMean across the outer border band.
    double borderVariance = 0.0;

    // Second pass over window pixels to compute the background border intensity variance.
    for (int pixelY = 0; pixelY < m_windowHeight; ++pixelY)
    {
        // Loops over every pixel column in row pixelY.
        for (int pixelX = 0; pixelX < m_windowWidth; ++pixelX)
        {
            // Skips interior pixels so only the outer 10% border band contributes to variance.
            if (pixelX >= borderWidth && pixelX < m_windowWidth - borderWidth &&
                pixelY >= borderHeight && pixelY < m_windowHeight - borderHeight)
                continue;

            // Computes intensity deviation of this border pixel from borderMean.
            const double difference =
                m_referenceWindow[(size_t)pixelY * m_windowWidth + pixelX] - borderMean;

            // Accumulates squared deviation into borderVariance.
            borderVariance += difference * difference;
        }
    }

    // Computes background intensity standard deviation across the border band.
    const float borderStdDev =
        (float)std::sqrt(borderVariance / (double)std::max(borderPixelCount, 1));

    // Sets foreground segmentation threshold at 2 standard deviations (floored at 8.0 intensity units).
    const float foregroundThreshold = 2.0f * std::max(borderStdDev, 4.0f);

    // Scans the interior region and marks pixels that differ significantly from the background mean as 255.
    for (int pixelY = borderHeight; pixelY < m_windowHeight - borderHeight; ++pixelY)
    {
        // Loops over interior pixel columns in row pixelY.
        for (int pixelX = borderWidth; pixelX < m_windowWidth - borderWidth; ++pixelX)
        {
            // Tests whether the interior pixel contrasts against the background mean beyond foregroundThreshold.
            if (std::fabs(m_referenceWindow[(size_t)pixelY * m_windowWidth + pixelX] -
                          (float)borderMean) > foregroundThreshold)
            {
                // Marks pixel as foreground (255) in the output binary mask.
                foregroundMask[(size_t)pixelY * m_windowWidth + pixelX] = 255;
            }
        }
    }
}
// Closes the vtracker namespace.
} // namespace vtracker

// Closes the cr namespace.
} // namespace cr
