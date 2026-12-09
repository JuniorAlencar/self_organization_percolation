#ifndef RAND_UTILS_HPP
#define RAND_UTILS_HPP

#include <boost/random/mersenne_twister.hpp>
#include <boost/random/normal_distribution.hpp>
#include <boost/random/uniform_int_distribution.hpp>
#include <boost/random/uniform_real_distribution.hpp>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <limits>
#include <random>

// Template function to clip a value within a specified [min, max] range
template<typename T>
T clip(T value, T min_val, T max_val) {
    if (value < min_val) return min_val;
    else if (value > max_val) return max_val;
    else return value;
}

// Class that encapsulates random number generation functionality
class all_random {
    private:
        // Mersenne Twister generator from Boost
        boost::random::mt19937 gen;
        int seed_val;

    public:
        // Constructor using a fixed seed.
        // If seed < 0, the generator will still be initialized, but it's expected
        // that the caller uses generate_random_seed() to get a valid seed.
        explicit all_random(int seed);
        
        int get_seed() const { return seed_val; }
        
        // Provides reference to the internal generator (useful for std::shuffle, etc.)
        inline boost::random::mt19937& get_gen() {
            return gen;
        }

        // Returns a uniformly distributed integer between [min, max]
        inline int uniform_int(const int min, const int max) {
            if (min == max) return min;
            boost::random::uniform_int_distribution<int> dist(min, max);
            return dist(gen);
        }

        // Returns a uniformly distributed double between [min, max)
        inline double uniform_real(const double min, const double max) {
            boost::random::uniform_real_distribution<double> dist(min, max);
            return dist(gen);
        }

        // Fast inline [0, 1) uniform double, IEEE-754 bit-identical to
        // boost::random::uniform_real_distribution<double>(0.0, 1.0)(gen) for mt19937.
        inline double uniform_real01() {
            return static_cast<double>(gen()) * (1.0 / 4294967296.0);
        }

        // Precomputes integer threshold T in [0, 2^32] such that for every uint32_t u,
        // (static_cast<uint64_t>(u) < T) is IEEE-754 bit-identical to
        // (uniform_real(0.0, 1.0) < p).
        static inline std::uint64_t bernoulli_threshold(const double p) {
            if (p <= 0.0) return 0ULL;
            if (p >= 1.0) return 0x100000000ULL;
            return static_cast<std::uint64_t>(std::ceil(p * 4294967296.0));
        }

        inline bool bernoulli_thresh(const std::uint64_t thresh) {
            const std::uint64_t u = static_cast<std::uint64_t>(gen());
            return u < thresh;
        }

        // Static utility function that generates a random seed across the full range of int
        static int generate_random_seed();

    };

#endif // RAND_UTILS_HPP
