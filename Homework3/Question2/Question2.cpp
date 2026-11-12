#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <fstream>
#include <algorithm>
#include <numeric>
using namespace std;

struct Point2D
{
    double x;
    double y;
};

struct GaussianComponent
{
    Point2D mean;
    double cov[2][2];
    double weight;
};

// Generates samples from four Gaussian distributions
class GaussianMixtureGenerator
{
private:
    vector<GaussianComponent> components;
    mt19937 rng;

public:
    GaussianMixtureGenerator(unsigned int seed = 42) : rng(seed)
    {
        components = {
            {{0.0, 0.0}, {{1.0, 0.2}, {0.2, 1.0}}, 0.35},
            {{0.8, 0.5}, {{1.0, 0.0}, {0.0, 1.0}}, 0.30},
            {{5.0, 5.0}, {{0.8, 0.1}, {0.1, 1.2}}, 0.20},
            {{-4.0, 4.0}, {{1.2, -0.2}, {-0.2, 0.7}}, 0.15}
        };
    }
    
    vector<Point2D> generateDataset(int n)
    {
        vector<Point2D> dataset;

        vector<double> weights;

        for (const auto& component : components)
        {
            weights.push_back(component.weight);
        }

        discrete_distribution<int> chooseComponent(
            weights.begin(), weights.end()
        );

        normal_distribution<double> standardNormal(0.0, 1.0);

        for (int i = 0; i < n; i++)
        {
            int k = chooseComponent(rng);
            const auto& g = components[k];

            double z1 = standardNormal(rng);
            double z2 = standardNormal(rng);

            // Cholesky decomposition for a 2x2 covariance
            double a = sqrt(g.cov[0][0]);
            double b = g.cov[1][0] / a;
            double c = sqrt(g.cov[1][1] - b * b);

            Point2D sample;

            sample.x = g.mean.x + a * z1;
            sample.y = g.mean.y + b * z1 + c * z2;

            dataset.push_back(sample);
        }

        return dataset;
    }
};

// Gaussian Mixture Model
class GaussianMixtureModel
{
private:
    int K;
    vector<GaussianComponent> components;
    mt19937 rng;

    /* Gaussian probability density
    Based on the equation:
    p(x | μ, Σ) = 1 / (2π * sqrt(|Σ|)) * exp(-0.5 * (x - μ)ᵀ * Σ⁻¹ * (x - μ)) */
    double gaussianPDF(
        const Point2D& point,
        const GaussianComponent& g)
    {
        double a = g.cov[0][0];
        double b = g.cov[0][1];
        double c = g.cov[1][0];
        double d = g.cov[1][1];

        double det = a * d - b * c;

        if (det <= 0.0)
        {
            return 0.0;
        }

        double dx = point.x - g.mean.x;
        double dy = point.y - g.mean.y;

        double quadratic = 
            (d * dx * dx 
            - (b + c) * dx * dy
            + a * dy * dy) / det;
        
        double PI = acos(-1.0);

        double normalization = 1.0 / (2.0 * PI * sqrt(det));

        return normalization * exp(-0.5 * quadratic);
    }

public:
    // Constructor creates a GMM with K components
    GaussianMixtureModel(int numComponents, unsigned int seed = 42)
        : K(numComponents), rng(seed)
    {
        components.resize(K);
    }

    /* Sets starting parameters for EM algorithm
    Means: Randomly selected training samples
    Covariance matrices: Initially identity matrices
    Mixture weights: initially equal, so each component has weight 1/K
    Ex: when K = 4, all four components initially have a weight of 0.25 */
    void initialize(const vector<Point2D>& data)
    {
        uniform_int_distribution<int> randomIndex(
            0, static_cast<int>(data.size()) - 1
        );

        for (int k = 0; k < K; k++)
        {
            int index = randomIndex(rng);

            components[k].mean = data[index];

            components[k].cov[0][0] = 1.0;
            components[k].cov[0][1] = 0.0;
            components[k].cov[1][0] = 0.0;
            components[k].cov[1][1] = 1.0;

            components[k].weight = 1.0 / K;
        }
    }

    /* Fits the GMM to the data using the EM algorithm
    E-step:
    r_{ik} = (pi_k * N(x_i | mu_k, Sigma_k)) / sum_{j=1}^K (pi_j * N(x_i | mu_j, Sigma_j)) 
    M-step: Update the parameters
    N_k = sum_{i=1}^N r_{ik}
    pi_k = N_k / N
    mu_k = 1/N_k * sum_{i=1}^N r_{ik} * x_i
    sigma_k = 1/N_k * sum_{i=1}^N r_{ik} * (x_i - mu_k)(x_i - mu_k)^T
    */
    void fit(const vector<Point2D>& data,
             int maxIterations = 200,
             double tolerance = 1e-6)
    {
        if (data.empty())
        {
            return;
        }

        int N = static_cast<int>(data.size());

        initialize(data);

        vector<vector<double>> responsibilities(
            N, vector<double>(K, 0.0));

        double previousLogLikelihood = -1e300;

        for (int iteration = 0; iteration < maxIterations; iteration++)
        {
            double logLikelihood = 0.0;

            // E-step: Calculate responsibilities
            for (int i = 0; i < N; i++)
            {
                double total = 0.0;

                for (int k = 0; k < K; k++)
                {
                    double probability = 
                        components[k].weight * 
                        gaussianPDF(data[i], components[k]);

                    responsibilities[i][k] = probability;
                    total += probability;
                }

                total = max(total, 1e-300);
                logLikelihood += log(total);

                for (int k = 0; k < K; k++)
                {
                    responsibilities[i][k] /= total;
                }
            }

            // Check convergence
            if (iteration > 0 &&
                abs(logLikelihood - previousLogLikelihood) < tolerance)
            {
                break;
            }

            previousLogLikelihood = logLikelihood;

            // M-step: Update parameters
            for (int k = 0; k < K; k++)
            {
                double Nk = 0.0;

                for (int i = 0; i < N; i++)
                {
                    Nk += responsibilities[i][k];
                }

                if (Nk < 1e-6)
                {
                    uniform_int_distribution<int> randomIndex(0, N - 1);

                    components[k].mean = data[randomIndex(rng)];

                    components[k].cov[0][0] = 1.0;
                    components[k].cov[0][1] = 0.0;
                    components[k].cov[1][0] = 0.0;
                    components[k].cov[1][1] = 1.0;

                    components[k].weight = 1e-6;
                    continue;
                }

                // Update mixture weight
                components[k].weight = Nk / N;

                // Update mean
                Point2D newMean = {0.0, 0.0};

                for (int i = 0; i < N; i++)
                {
                    newMean.x += responsibilities[i][k] * data[i].x;
                    newMean.y += responsibilities[i][k] * data[i].y;
                }

                newMean.x /= Nk;
                newMean.y /= Nk;

                components[k].mean = newMean;

                // Update covariance
                double covXX = 0.0;
                double covXY = 0.0;
                double covYY = 0.0;

                for (int i = 0; i < N; i++)
                {
                    double dx = data[i].x - newMean.x;
                    double dy = data[i].y - newMean.y;

                    double r = responsibilities[i][k];

                    covXX += r * dx * dx;
                    covXY += r * dx * dy;
                    covYY += r * dy * dy;
                }

                const double regularization = 1e-2;

                components[k].cov[0][0] = 
                    covXX / Nk + regularization;

                components[k].cov[0][1] = covXY / Nk;
                components[k].cov[1][0] = covXY / Nk;

                components[k].cov[1][1] = 
                    covYY / Nk + regularization;
            }
        }
    }

    /* Calculates the loglikelihood:
    log(L) = sum_{i=1}^N log(sum_{k=1}^K pi_k * N(x_i | mu_k, Sigma_k)) */
    double calculateLogLikelihood(const vector<Point2D>& data)
    {
        double logLikelihood = 0.0;

        for (const auto& point : data)
        {
            double probability = 0.0;

            for (int k = 0; k < K; k++)
            {
                probability += components[k].weight *
                               gaussianPDF(point, components[k]);
            }

            logLikelihood += log(max(probability, 1e-300));
        }

        return logLikelihood;
    }
};

/* For each candidate model order K = 1,...,10:
1. Divide the dataset into 10 folds
2. Train the GMM on 9 folds using EM
3. Evaluate log-likelihood on the remaining fold
4. Repeat until all 10 folds have been used for validation
5. Select the model order with the highest average validation log-likelihood
*/
class GMMCrossValidator 
{
private:
    int numFolds;
    mt19937 rng;

public:
    GMMCrossValidator(int folds = 10, unsigned int seed = 42) 
        : numFolds(folds), rng(seed)
    {
    }

    int selectModelOrder(const vector<Point2D>& data, bool verbose = true)
    {
        int N = static_cast<int>(data.size());

        vector<int> indices(N);
        iota(indices.begin(), indices.end(), 0);

        shuffle(indices.begin(), indices.end(), rng);

        int bestK = 1;
        double bestScore = -1e300;

        for (int K = 1; K <= 10; K++)
        {
            double totalLogLikelihood = 0.0;
            int totalValidationSamples = 0;

            for (int fold = 0; fold < numFolds; fold++)
            {
                vector<Point2D> trainingData;
                vector<Point2D> validationData;

                for (int i = 0; i < N; i++)
                {
                    if (i % numFolds == fold)
                    {
                        validationData.push_back(data[indices[i]]);
                    }
                    else
                    {
                        trainingData.push_back(data[indices[i]]);
                    }
                }

                double bestTrainingScore = -1e300;
                double bestValidationScore = -1e300;

                for (int restart = 0; restart < 5; restart++)
                {
                    GaussianMixtureModel model(
                        K, 42 + K * 100 + fold * 10 + restart
                    );

                    model.fit(trainingData);

                    double trainingScore = 
                        model.calculateLogLikelihood(trainingData);

                    if (isfinite(trainingScore) &&
                        trainingScore > bestTrainingScore)
                    {
                        bestTrainingScore = trainingScore;

                        bestValidationScore = 
                            model.calculateLogLikelihood(validationData);
                    }
                }

                totalLogLikelihood += bestValidationScore;

                totalValidationSamples +=
                    static_cast<int>(validationData.size());
            }

            double averageScore = 
                totalLogLikelihood / totalValidationSamples;
            
            if (verbose)
            {
                cout << "K = " << K
                 << " | Average Validation Log-Likelihood = "
                 << averageScore << endl;
            }

            if (averageScore > bestScore)
            {
                bestScore = averageScore;
                bestK = K;
            }
        }

        return bestK;
    }
};

class GMMExperiment
{
private:
    int repetitions;
    int frequencies[3][10] = {};

public:
    GMMExperiment(int numRepetitions = 100) 
        : repetitions(numRepetitions)
    {
    }

    void run()
    {
        int sampleSizes[3] = {10, 100, 1000};

        for (int s = 0; s < 3; s++)
        {
            int N = sampleSizes[s];

            cout << "\nDataset Size: " << N << endl;

            for (int r = 0; r < repetitions; r++)
            {
                GaussianMixtureGenerator generator(42 + r);

                vector<Point2D> data = 
                    generator.generateDataset(N);

                GMMCrossValidator validator(
                    10, 1000 + r
                );

                int selectedK = 
                    validator.selectModelOrder(data, false);

                frequencies[s][selectedK - 1]++;

                cout << "Repetition " << r + 1
                     << " | Selected K = "
                     << selectedK << endl;
            }
        }
    }

    void printResults()
    {
        cout << "\n================== MODEL ORDER SELECTION ==================\n";

        cout << "K\tN=10\tN=100\tN=1000\n";

        for (int k = 0; k < 10; k++)
        {
            cout << k + 1;

            for (int s = 0; s < 3; s++)
            {
                cout << "\t" << frequencies[s][k];
            }

            cout << endl;
        }
    }

    void saveResults(const string& filename)
    {
        ofstream file(filename);

        if (!file.is_open())
        {
            cout << "Error: Could not open " << filename << endl;
            return;
        }

        // Write CSV header
        file << "K,N=10,N=100,N=1000\n";

        // Write frequency counts for K = 1 through 10
        for (int k = 0; k < 10; k++)
        {
            file << k + 1;

            for (int s = 0; s < 3; s++)
            {
                file << "," << frequencies[s][k];
            }

            file << "\n";
        }

        file.close();

        cout << "Result saved to " << filename << endl;
    }
};

int main()
{
    cout << "========== QUESTION 2 ==========\n";

    GMMExperiment experiment(100);

    experiment.run();
    experiment.printResults();

    experiment.saveResults("Q2_ModelOrder_Frequencies.csv");

    return 0;
}