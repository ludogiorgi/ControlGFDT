# --------------------------------------------------------------------------
# Optimal Control of Lorenz '96 with Spatially Uniform Forcing via FDT
# --------------------------------------------------------------------------
# This script adapts the original optimal control framework to the
# stochastic Lorenz '96 system. It finds the optimal control direction u*
# by performing a parallel search over multiple random initial conditions,
# sorts the results, and generates a comprehensive multi-panel figure for
# analysis of the control strategy in a chaotic, high-dimensional system.
# --------------------------------------------------------------------------

using Pkg
Pkg.activate(".")

using Plots
using Statistics
using LinearAlgebra
using LaTeXStrings
using StaticArrays
using Printf
using Random
using ThreadsX
using StatsBase
using Measures
using ProgressBars
using Interpolations
using Trapz
using HDF5
using Dates
using FFTW
using QuadGK
##

# ==========================================================================
# SECTION 1: LORENZ '96 SYSTEM DEFINITION & SIMULATION 
# ==========================================================================

@inline function lorenz96_drift(x::SVector{D,Float64}, p) where D
    dxdt = MVector{D, Float64}(undef)
    for i in 1:D
        i_p1 = mod1(i + 1, D); i_m1 = mod1(i - 1, D); i_m2 = mod1(i - 2, D)
        dxdt[i] = (x[i_p1] - x[i_m2]) * x[i_m1] - x[i] + p.F
    end
    return SVector(dxdt)
end

function simulate_lorenz96_sde(dt, T_sim, σ, p, resolution)
    num_integration_steps = round(Int, T_sim / dt)
    num_saved_steps = div(num_integration_steps, resolution)
    x_ts = Matrix{Float64}(undef, num_saved_steps, p.D)
    rng = MersenneTwister(123)
    x_prev = SVector{p.D, Float64}(p.F * randn(rng, p.D))
    sqrt_dt_σ = sqrt(dt) * σ
    saved_idx = 1
    for i in 1:num_integration_steps
        if (i - 1) % resolution == 0 && saved_idx <= num_saved_steps
            x_ts[saved_idx, :] .= x_prev
            saved_idx += 1
        end
        noise_vec = SVector{p.D, Float64}(randn(rng, p.D))
        x_new = x_prev + lorenz96_drift(x_prev, p) * dt + noise_vec * sqrt_dt_σ
        x_prev = x_new
    end
    return x_ts
end

D = 10       # Dimension of the Lorenz '96 system
σ = 0.5      # Noise intensity
MODEL_PARAMS = (F=8.0, D=D)

# --- 3.1 System Characterization ---
DT = 0.001
RESOLUTION = 10
DT_SAVE = DT * RESOLUTION
T_SIM = 10_000.0
T_CONTROL = 1.0

println("Simulating unperturbed Lorenz '96 system (D=$D)...")
@time x_timeseries = simulate_lorenz96_sde(DT, T_SIM, σ, MODEL_PARAMS, RESOLUTION)

##
# Save simulation results and parameters to HDF5 file
println("Saving simulation results to HDF5 file...")
h5open("lorenz96_simulation_data.h5", "w") do file
    # Save the time series data
    write(file, "x_timeseries", x_timeseries)
    
    # Save integration parameters
    write(file, "DT", DT)
    write(file, "T_SIM", T_SIM)
    write(file, "sigma", σ)
    write(file, "F", MODEL_PARAMS.F)
    write(file, "D", MODEL_PARAMS.D)
    write(file, "RESOLUTION", RESOLUTION)
    write(file, "DT_SAVE", DT_SAVE)
    write(file, "T_CONTROL", T_CONTROL)
    
    # Save derived quantities for reference
    write(file, "num_integration_steps", round(Int, T_SIM / DT))
    write(file, "num_saved_steps", size(x_timeseries, 1))
    write(file, "total_simulation_time", T_SIM)
    write(file, "save_interval", DT_SAVE)
    
    # Add metadata
    attrs(file)["description"] = "Lorenz '96 system simulation data"
    attrs(file)["created_at"] = string(now())
    attrs(file)["script_version"] = "control_lorenz96_new2.jl"
end
println("Simulation data saved to lorenz96_simulation_data.h5")

##
# ==========================================================================
# DATA LOADING EXAMPLE - How to read back all the saved data
# ==========================================================================

"""
Example function to load simulation data from HDF5 file.
This can be used in a separate script to load previously saved data.
"""
function load_simulation_data(filename="lorenz96_simulation_data.h5")
    println("Loading simulation data from $filename...")
    
    h5open(filename, "r") do file
        # Load the time series data
        x_timeseries_loaded = read(file, "x_timeseries")
        
        # Load integration parameters
        DT_loaded = read(file, "DT")
        T_SIM_loaded = read(file, "T_SIM")
        sigma_loaded = read(file, "sigma")
        F_loaded = read(file, "F")
        D_loaded = read(file, "D")
        RESOLUTION_loaded = read(file, "RESOLUTION")
        DT_SAVE_loaded = read(file, "DT_SAVE")
        T_CONTROL_loaded = read(file, "T_CONTROL")
        
        # Load derived quantities
        num_integration_steps_loaded = read(file, "num_integration_steps")
        num_saved_steps_loaded = read(file, "num_saved_steps")
        total_simulation_time_loaded = read(file, "total_simulation_time")
        save_interval_loaded = read(file, "save_interval")
        
        # Load metadata
        description = attrs(file)["description"]
        created_at = attrs(file)["created_at"]
        script_version = attrs(file)["script_version"]
        
        println("Successfully loaded data:")
        println("  - Time series dimensions: $(size(x_timeseries_loaded))")
        println("  - Integration timestep: $DT_loaded")
        println("  - Total simulation time: $T_SIM_loaded")
        println("  - Noise intensity: $sigma_loaded")
        println("  - Forcing parameter F: $F_loaded")
        println("  - System dimension D: $D_loaded")
        println("  - Save resolution: $RESOLUTION_loaded")
        println("  - Control horizon: $T_CONTROL_loaded")
        println("  - Created: $created_at")
        println("  - Script version: $script_version")
        
        # Return all loaded data as a named tuple for easy access
        return (
            x_timeseries = x_timeseries_loaded,
            DT = DT_loaded,
            T_SIM = T_SIM_loaded,
            sigma = sigma_loaded,
            F = F_loaded,
            D = D_loaded,
            RESOLUTION = RESOLUTION_loaded,
            DT_SAVE = DT_SAVE_loaded,
            T_CONTROL = T_CONTROL_loaded,
            num_integration_steps = num_integration_steps_loaded,
            num_saved_steps = num_saved_steps_loaded,
            total_simulation_time = total_simulation_time_loaded,
            save_interval = save_interval_loaded,
            metadata = (
                description = description,
                created_at = created_at,
                script_version = script_version
            )
        )
    end
end


loaded_data = load_simulation_data("lorenz96_simulation_data.h5")
x_timeseries = loaded_data.x_timeseries
DT = loaded_data.DT_SAVE
T_SIM = loaded_data.T_SIM
D = loaded_data.D
σ = loaded_data.sigma
F = loaded_data.F
RESOLUTION = loaded_data.RESOLUTION
MODEL_PARAMS = (F=F, D=D)

##

# ==========================================================================
# SECTION 2: CORE NUMERICAL AND UTILITY FUNCTIONS
# ==========================================================================

"""
Computes the receptivity matrix M directly from discrete data series.
"""

function compute_M_matrix_discrete(
    u::SVector,
    R_interpolators, # Pre-computed interpolators (any type)
    T_control::Float64,              # The control horizon, T
    num_integration_points::Int = 1000 # Number of points for accurate integration
)
    D = length(u)
    N_OBS = length(R_interpolators)

    # Define a fine time grid for the integration variable
    fine_lag_grid = range(0.0, stop=T_control, length=num_integration_points)
    
    # Pre-calculate the dot product u · R_i(τ) on the fine grid for each observable
    scalar_vals_fine = [
        [sum(u[j] * R_interpolators[i][j](τ) for j in 1:D) for τ in fine_lag_grid]
        for i in 1:N_OBS
    ]

    # Compute the M matrix using trapz on the fine grid
    M = Matrix{Float64}(undef, N_OBS, N_OBS)
    indices_to_compute = [(i, j) for i in 1:N_OBS for j in i:N_OBS]

    for (i, j) in indices_to_compute
        # Evaluate the integrand on the fine grid
        integrand_values = scalar_vals_fine[i] .* scalar_vals_fine[j]
        
        # Use trapz on the fine grid for an accurate integral
        M[i, j] = trapz(fine_lag_grid, integrand_values)
    end

    return Symmetric(M, :U)
end

"""
Pre-computes the C_ij matrices directly from discrete data series.
"""

function compute_C_matrices_discrete(
    R_interpolators, # Pre-computed interpolators (any type)
    T_control::Float64,              # The control horizon, T
    num_integration_points::Int = 1000 # Number of points for accurate integration
)
    N_OBS = length(R_interpolators)
    D = length(R_interpolators[1])  # Number of spatial components

    # Define a fine time grid for integration
    fine_lag_grid = range(0.0, stop=T_control, length=num_integration_points)

    # Pre-calculate R_i(τ) on the fine grid for each observable
    R_vals_fine = [
        [SVector{D}([R_interpolators[i][j](τ) for j in 1:D]) for τ in fine_lag_grid]
        for i in 1:N_OBS
    ]
    
    # Compute the C_ij matrices using trapz on the fine grid
    C_matrices = [Matrix{Float64}(undef, D, D) for _ in 1:N_OBS, _ in 1:N_OBS]

    # Use ThreadsX for potential parallelism
    ThreadsX.foreach(CartesianIndices((N_OBS, N_OBS))) do idx
        i, j = idx[1], idx[2]
        if i <= j
            # Evaluate the integrand R_i(τ) * R_j(τ)' on the fine grid
            integrand_matrix_values = [
                R_vals_fine[i][k] * R_vals_fine[j][k]'
                for k in 1:num_integration_points
            ]
            
            # Use trapz on the fine grid for an accurate integral
            integral_mat = trapz(fine_lag_grid, integrand_matrix_values)

            C_matrices[i, j] = integral_mat
            if i != j
                C_matrices[j, i] = integral_mat'
            end
        end
    end

    return C_matrices
end

"""
Creates an interpolator for the optimal signal f*(t) from interpolated response functions.
"""
function create_f_star_interpolator(u, λ, R_interpolators, T, num_points=200)
    D = length(u)
    N_OBS = length(R_interpolators)
    
    # Create time points for f*(t) - note that f*(t) is defined for t ∈ [0, T]
    time_points = range(0.0, T, length=num_points)
    
    # Calculate f*(t) at each time point
    # f*(t) = Σᵢ λᵢ * (u · Rᵢ(T-t))
    f_star_discrete = zeros(num_points)
    for (k, t) in enumerate(time_points)
        lag = T - t  # Convert time t to lag τ = T - t
        for i in 1:N_OBS
            # Calculate u · Rᵢ(lag) using the interpolators
            scalar_projection = sum(u[j] * R_interpolators[i][j](lag) for j in 1:D)
            f_star_discrete[k] += λ[i] * scalar_projection
        end
    end
    
    # Return a standard interpolator for f*(t)
    return linear_interpolation(time_points, f_star_discrete, extrapolation_bc=0.0)
end

function calculate_response_functions_fdt(x_ts, dt, max_lag_T, D)
    m1 = vec(mean(x_ts, dims=1)); x_centered = x_ts .- m1'; C0 = cov(x_centered); C0_inv = inv(C0)
    max_lag_steps = round(Int, max_lag_T / dt); lags = 0:max_lag_steps; num_lags = length(lags)
    C_tau = Array{Float64, 3}(undef, num_lags, D, D)
    Threads.@threads for j in 1:D; for i in 1:D
        C_tau[:, i, j] = crosscov(x_centered[:, i], x_centered[:, j], lags, demean=false)
    end; end
    R_tau_matrix = Array{Float64, 3}(undef, num_lags, D, D)
    for k in 1:num_lags; R_tau_matrix[k, :, :] = -C_tau[k, :, :] * C0_inv; end
    R_functions = [R_tau_matrix[:, i, :] for i in 1:D]
    return R_functions
end

function create_central_target_vector(D::Int, region_percentage::Float64, target_decrease::Float64)
    num_modes_in_region = round(Int, D * region_percentage)
    if num_modes_in_region == 0 && D > 0; num_modes_in_region = 1; end
    center_index = D / 2.0
    start_index = round(Int, center_index - num_modes_in_region / 2.0 + 1)
    end_index = start_index + num_modes_in_region - 1
    delta_m_vec = zeros(Float64, D)
    delta_m_vec[max(1, start_index):min(D, end_index)] .= target_decrease
    return delta_m_vec
end

"""
Creates a smooth, Gaussian-shaped target vector.

# Arguments
- `D`: The dimension of the vector.
- `region_percentage`: Controls the width of the Gaussian curve. A value of 0.5 means the 
  effective width covers 50% of the modes.
- `target_decrease`: The peak value of the curve at its center.
"""
function create_gaussian_target_vector(D::Int, region_percentage::Float64, target_decrease::Float64)
    # The center of the Gaussian bell curve (μ)
    μ = (D + 1) / 2.0

    # The effective width of the target region in number of modes.
    # We define this width to contain 4 standard deviations (4σ), which covers ~95% of the curve.
    width_in_modes = D * clamp(region_percentage, 0.0, 1.0)
    
    # Calculate the standard deviation (σ) based on the width.
    # A small epsilon is added to prevent division by zero if the percentage is zero.
    σ = width_in_modes / 4.0 + 1e-9

    # Generate the vector of indices from 1 to D
    indices = 1:D

    # Apply the Gaussian function f(x) = A * exp(-(x - μ)^2 / (2 * σ^2)) to each index
    delta_m_vec = @. target_decrease * exp(-((indices - μ)^2) / (2 * σ^2))

    return delta_m_vec
end

"""
Creates a smooth, "flattop" Gaussian-shaped target vector.

This shape has a flat plateau at its center and smooth, tapering shoulders,
providing a blend between a step function and a Gaussian curve.

# Arguments
- `D`: The dimension of the vector.
- `region_percentage`: Controls the total width of the shape.
- `target_decrease`: The value of the flat plateau at the center.
- `flatness_exponent`: An integer controlling the shape.
    - `1`: A standard Gaussian curve.
    - `>1`: An increasingly flat top with steeper sides (e.g., 2, 4, 8).
"""
function create_flattop_gaussian_target_vector(
    D::Int, 
    region_percentage::Float64, 
    target_decrease::Float64; 
    flatness_exponent::Int=4
)
    # The center of the curve (μ)
    μ = (D + 1) / 2.0

    # The effective width of the target region, defined as 4 standard deviations (4σ).
    width_in_modes = D * clamp(region_percentage, 0.0, 1.0)
    
    # Calculate the standard deviation (σ) based on the width.
    # Add a small epsilon to prevent division by zero if the percentage is zero.
    σ = width_in_modes / 4.0 + 1e-9

    # Generate the vector of indices from 1 to D
    indices = 1:D

    # Apply the super-Gaussian function: f(x) = A * exp(-( |(x-μ)/σ| )^(2n))
    # where n is the flatness_exponent.
    # This creates a flat plateau instead of a sharp peak.
    z = @. abs((indices - μ) / σ)
    delta_m_vec = @. target_decrease * exp(-(z^(2 * flatness_exponent)))

    return delta_m_vec
end

"""
Create interpolators for response functions to avoid recalculating them.
"""
function create_response_interpolators(R_funcs_raw::Vector{<:Matrix}, dt_raw::Float64)
    num_lags_raw, D = size(R_funcs_raw[1])
    N_OBS = length(R_funcs_raw)
    
    # Create time points for the raw data (lag points)
    lag_points_raw = 0.0:dt_raw:((num_lags_raw - 1) * dt_raw)
    
    # Create interpolators for each spatial component of each response function
    R_interpolators = [
        [linear_interpolation(lag_points_raw, R_funcs_raw[i][:, j], extrapolation_bc=Line()) for j in 1:D]
        for i in 1:N_OBS
    ]
    
    return R_interpolators
end

# ==========================================================================
# SECTION 3: PRE-COMPUTATION
# ==========================================================================

T_CONTROL = 1.0
N_OBS = D
delta_m_vec = create_flattop_gaussian_target_vector(D, 0.5, -0.2)

# plot(delta_m_vec, label="Target Vector", xlabel="Mode", ylabel="Amplitude", title="Central Target Vector")

# --- 3.3 Pre-compute constant data structures ---
println("\nPre-computing response functions and interpolators (once)...")
@time R_functions_raw = calculate_response_functions_fdt(x_timeseries, DT, T_CONTROL, D)

##

time_steps, N = size(x_timeseries)

x_ts = x_timeseries
m1 = vec(mean(x_ts, dims=1)); x_centered = x_ts .- m1'; C0 = cov(x_centered); C0_inv = inv(C0)

linear_score = zeros(time_steps, N)
for i in 1:time_steps
    linear_score[i, :] = C0_inv * x_centered[i, :]
end

endindex = 1000
score_response_array = zeros(endindex, N)

score_response_array .+= -real.(ifft(fft(x_ts) .* ifft(linear_score))[1:endindex, :])
##

plot(score_response_array[1:101,5])
plot!(R_functions_raw[2][:,6])
##
function linear_response_function(pixel_value, score_values; skip = 1, pow = 1)
    N = size(pixel_value)[1]
    Ne = size(pixel_value)[3]
    endindex = size(pixel_value[:, :, :, 1:skip:end])[end]÷2
    score_response_array = zeros(N, N, endindex); 
    @info "Computing Linear Response Function"
    for i in ProgressBar(1:Ne)    
            # The N^2 is due to fft stuff
            # The "two" is due to the Fokker-Planck equation having that factor of 1/2 in front of the diffusion term
        score_response_array .+= -real.(ifft(fft(pixel_value[:, :, i, 1:skip:end] .^pow ) .* ifft(score_values[:, :, i, 1:skip:end]))[:, :, 1:endindex]/Ne)
    end
    return score_response_array
end






##

plot(R_functions_raw_opt[1][:, 1], label="R_1(τ)", xlabel="Lag τ", ylabel="Response", title="Response Function R_1(τ)")
plot!(R_functions_raw[1][:, 1])



##
# Create interpolators once to avoid recalculating them
println("Creating response function interpolators...")
R_interpolators = create_response_interpolators(R_functions_raw, DT)

# The C_matrices are now computed using the interpolators
println("Computing C-matrices using interpolators...")
C_matrices = compute_C_matrices_discrete(R_interpolators, T_CONTROL)
##
# --- 3.4 Define optimization constants ---
REGULARIZATION_ALPHA = 1e-7
MAX_ITERATIONS = 300
CONVERGENCE_TOL = 1e-10
STEP_SIZE = 0.0001

println("Pre-computation complete.")

# ==========================================================================
# SECTION 4: PARALLEL OPTIMIZATION SEARCH
# ==========================================================================

function find_optimal_u(
    u_initial::SVector{D, Float64},
    R_interpolators, # Pre-computed interpolators (any type)
    C_mats::Array{<:Matrix, 2},
    delta_m::Vector{Float64},
    T::Float64,
    N::Int
) where D
    u_k = u_initial
    cost_history = Float64[]
    lambda_k = Vector{Float64}(undef, N)

    for k in 1:MAX_ITERATIONS
        M_matrix = compute_M_matrix_discrete(u_k, R_interpolators, T)
        M_reg = M_matrix + REGULARIZATION_ALPHA * I
        lambda_k = -(M_reg \ delta_m)
        cost = 0.5 * dot(lambda_k, M_matrix * lambda_k)
        push!(cost_history, cost)

        Q_matrix = sum(lambda_k[i] * lambda_k[j] * C_mats[i,j] for i in 1:N, j in 1:N)

        eigen_decomp = eigen(Symmetric(Q_matrix))
        idx_max_eig = argmax(eigen_decomp.values)
        u_next_raw = SVector{D, Float64}(eigen_decomp.vectors[:, idx_max_eig])

        if dot(u_k, u_next_raw) < 0
            u_next_raw = -u_next_raw
        end

        u_k_plus_1 = normalize((1 - STEP_SIZE) * u_k + STEP_SIZE * u_next_raw)
        change = 1.0 - abs(dot(u_k, u_k_plus_1))
        u_k = u_k_plus_1

        if change < CONVERGENCE_TOL; break; end
    end
    
    # Value at max lag (τ = T) corresponds to evaluating the interpolator at T
    f_at_zero = sum(λ_val * sum(u_k[j] * R_interpolators[i][j](T) for j in 1:D) for (i, λ_val) in enumerate(lambda_k))
    if f_at_zero < 0
        u_k = -u_k
    end

    return (u_final=u_k, lambda_final=lambda_k, final_cost=last(cost_history), history=cost_history)
end

# --- 4.1 Define and run the parallel search ---
NUM_INITIAL_CONDITIONS = 16
println("\n--- Starting parallel search with $NUM_INITIAL_CONDITIONS initial conditions... ---")

initial_conditions = Vector{SVector{D, Float64}}(undef, NUM_INITIAL_CONDITIONS)
base_direction = normalize(SVector{D, Float64}(delta_m_vec))
perturbation_strength = 0.001
rng = MersenneTwister(42)

for i in 1:NUM_INITIAL_CONDITIONS
    perturbation = SVector{D, Float64}(randn(rng, D)) * perturbation_strength
    initial_conditions[i] = normalize(base_direction + perturbation)
end

results = ThreadsX.map(
    u_init -> find_optimal_u(
        u_init, R_interpolators, C_matrices, delta_m_vec, T_CONTROL, N_OBS
    ),
    initial_conditions
)

println("Parallel search complete.")

# ==========================================================================
# SECTION 5: ANALYSIS OF RESULTS
# ==========================================================================

# --- 5.1 Sort all results by their final cost ---
sorted_results = sort(results, by = r -> r.final_cost)

# --- 5.2 Extract optimal solution and data for plotting ---
best_result = sorted_results[1]
u_star = best_result.u_final
lambda_star = best_result.lambda_final
optimal_cost_history = best_result.history
M_star = compute_M_matrix_discrete(u_star, R_interpolators, T_CONTROL)

println(norm(M_star * lambda_star + delta_m_vec))


plt1 = plot(optimal_cost_history)

plt2 = plot(delta_m_vec)
plt2 = plot!(.-M_star * lambda_star, label="M*λ*")

plot(plt1, plt2, layout=(2, 1), size=(800, 600), title="Cost Convergence and Target Deviation",
     xlabel="Iteration", ylabel="Cost / Deviation", legend=:topright, dpi=300)
##



# plot(M_star * lambda_star)
# plot!(.-delta_m_vec)


println("\n--- Global Optimal Solution Found ---")
@printf "Optimal u* starts with: [%.4f, %.4f, %.4f, ...]\n" u_star[1] u_star[2] u_star[3]
@printf "Final Minimum Cost (Energy): %.6e\n" best_result.final_cost

# ==========================================================================
# SECTION 6: PLOTTING
# ==========================================================================
println("\nGenerating final multi-panel figure...")

gr()

m1_0 = vec(mean(x_timeseries, dims=1))  # Unperturbed mean state
# --- Panel 1,1: Unperturbed System Mean State ---
p11 = bar(1:D, m1_0, title="Unperturbed Mean State ⟨x⟩₀", xlabel="Mode Index i", ylabel="Mean Value", legend=false, linecolor=:auto)

# --- Panel 1,2: Optimal Control Direction u* ---
p12 = bar(1:D, u_star, title="Optimal Control Direction u*", xlabel="Mode Index i", ylabel="Component Value", legend=false, linecolor=:auto)
plot!(p12, 1:D, delta_m_vec, seriestype=:line, linewidth=3, color=:red, marker=:circle, markersize=4, label="Target Δm")

# --- Panel 2,1: Top N Optimal f(t) Shapes ---
p21 = plot(title="Optimal f*(t) Shapes", xlabel="Time t", ylabel="Amplitude f*(t)", legend=false)
time_pts_plot = range(0, T_CONTROL, length=200)
colors = cgrad(:viridis, length(sorted_results), categorical=true)

for i in 1:min(length(sorted_results), 16)
    res = sorted_results[i]
    # Create an interpolator for the specific f*(t) to plot a smooth curve
    f_interpolator = create_f_star_interpolator(res.u_final, res.lambda_final, R_interpolators, T_CONTROL)
    f_optimal_signal = f_interpolator.(time_pts_plot)
    plot!(p21, time_pts_plot, f_optimal_signal, lw=(i==1 ? 3 : 1.5), color=colors[i], alpha=0.8)
end

# --- Panel 2,2: Cost Convergence for Top N Runs ---
p22 = plot(title="Cost Convergence", xlabel="Iteration", ylabel="Cost (Energy)", yaxis=:log10, legend=false)
for i in 1:min(length(sorted_results), 16)
    plot!(p22, sorted_results[i].history, lw=(i==1 ? 3 : 1.5), color=colors[i], alpha=0.8)
end

# --- Combine all panels into a single figure ---
final_figure = plot(p11, p12, p21, p22, layout=@layout([A B; C D]), size=(1200, 900), left_margin=5mm, bottom_margin=5mm, plot_title="Optimal Control Analysis for Lorenz '96 (D=$D)", dpi=300)

display(final_figure)
##
# ==========================================================================
# SECTION 7: ENSEMBLE VERIFICATION
# ==========================================================================

# ... (Ensemble verification code remains the same, but uses an interpolated f*)

println("\n--- Verifying control protocol with an ensemble simulation... ---")

# --- 7.1 Setup the controlled simulation ---
NUM_ENSEMBLE = 96000 # Number of trajectories to simulate

# Create the optimal temporal signal function f*(t) using an interpolator
f_optimal_func = create_f_star_interpolator(u_star, lambda_star, R_interpolators, T_CONTROL)

# ... (Rest of the verification simulation is unchanged)
function simulate_lorenz96_sde_controlled(x_initial, dt, T_control, σ, p, u_control, f_control_func)
    num_steps = round(Int, T_control / dt)
    x_prev = SVector{p.D, Float64}(x_initial)
    sqrt_dt_σ = sqrt(dt) * σ
    rng = MersenneTwister()
    for i in 1:num_steps
        t = (i - 1) * dt
        control_force = u_control * f_control_func(t)
        noise_vec = SVector{p.D, Float64}(randn(rng, p.D))
        drift_term = lorenz96_drift(x_prev, p) + control_force
        x_new = x_prev + drift_term * dt + noise_vec * sqrt_dt_σ
        x_prev = x_new
    end
    return x_prev
end

initial_ensemble_indices = rand(1:size(x_timeseries, 1), NUM_ENSEMBLE)
initial_conditions_ensemble = [x_timeseries[i, :] for i in initial_ensemble_indices]
final_states_ensemble = Matrix{Float64}(undef, NUM_ENSEMBLE, D)
pbar = ProgressBar(1:NUM_ENSEMBLE)
Threads.@threads for i in pbar
    final_states_ensemble[i, :] = simulate_lorenz96_sde_controlled(
        initial_conditions_ensemble[i], 0.1*DT, T_CONTROL, σ, MODEL_PARAMS, u_star, f_optimal_func
    )
end
final_mean_controlled = vec(mean(final_states_ensemble, dims=1))
target_mean = m1_0 - M_star * lambda_star
println("Ensemble simulation complete.")
p_verification = plot(1:D, m1_0, label="Initial Mean", seriestype=:line, marker=:circle, linewidth=2, xlabel="Mode Index i", ylabel="Mean Value", title="Control Verification: Mean State Comparison", legend=:bottomleft, size=(900, 600))
plot!(p_verification, 1:D, target_mean, label="Target Mean", seriestype=:line, marker=:square, linewidth=2, linestyle=:dash)
plot!(p_verification, 1:D, final_mean_controlled, seriestype=:line, marker=:diamond, linewidth=2, linestyle=:dot, label="Achieved Mean (Ensemble)", color=:green)
display(p_verification)