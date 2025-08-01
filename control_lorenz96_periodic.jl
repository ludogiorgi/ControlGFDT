# --------------------------------------------------------------------------
# Optimal Control of Lorenz '96 with Spatially Uniform Forcing via FDT
# (Adapted for Periodic Systems)
# --------------------------------------------------------------------------
# This script adapts the original optimal control framework to the
# stochastic Lorenz '96 system, exploiting its spatial periodicity.
# The response function is represented compactly as a single D x T matrix,
# from which all response vectors are constructed.
# It finds the optimal control direction u* by performing a parallel search
# over multiple random initial conditions, sorts the results, and generates
# a comprehensive multi-panel figure for analysis.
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

D = 60       # Dimension of the Lorenz '96 system
σ = 0.5      # Noise intensity
MODEL_PARAMS = (F=8.0, D=D)

# --- 1.1 System Characterization ---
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
    write(file, "x_timeseries", x_timeseries)
    write(file, "DT", DT); write(file, "T_SIM", T_SIM); write(file, "sigma", σ)
    write(file, "F", MODEL_PARAMS.F); write(file, "D", MODEL_PARAMS.D)
    write(file, "RESOLUTION", RESOLUTION); write(file, "DT_SAVE", DT_SAVE)
    write(file, "T_CONTROL", T_CONTROL)
    attrs(file)["description"] = "Lorenz '96 system simulation data"
    attrs(file)["created_at"] = string(now())
    attrs(file)["script_version"] = "control_lorenz96_periodic.jl"
end
println("Simulation data saved to lorenz96_simulation_data.h5")

##
# ==========================================================================
# DATA LOADING (if running from saved data)
# ==========================================================================
function load_simulation_data(filename="lorenz96_simulation_data.h5")
    data = h5open(filename, "r") do file
        x_timeseries = read(file, "x_timeseries")
        DT = read(file, "DT")
        T_SIM = read(file, "T_SIM")
        D = read(file, "D")
        sigma = read(file, "sigma")
        F = read(file, "F")
        RESOLUTION = read(file, "RESOLUTION")
        DT_SAVE = read(file, "DT_SAVE")
        T_CONTROL = read(file, "T_CONTROL")
        return (
            x_timeseries = x_timeseries, 
            DT_SAVE = DT_SAVE, 
            T_SIM = T_SIM, 
            D = D,
            sigma = sigma,
            F = F,
            RESOLUTION = RESOLUTION,
            T_CONTROL = T_CONTROL
        )
    end
    return data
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
# SECTION 2: CORE NUMERICAL AND UTILITY FUNCTIONS (ADAPTED FOR PERIODICITY)
# ==========================================================================

"""
Computes the base response functions for a periodic system using FDT.

Due to spatial periodicity, the response matrix R(τ) is circulant. We only
need to compute its first column, R_{i,1}(τ) for all i, which gives the
response of every mode to a perturbation on mode 1.

# Returns
- A matrix of size `(max_lag_index, D)`, where column `i` is the time series
  for the base response function `R_{i,1}(τ)`.
"""
function calculate_response_functions_fdt_periodic(x_ts, dt, max_lag_T, D)
    max_lag_index = round(Int, max_lag_T / dt)+1
    num_steps = size(x_ts, 1)
    m1 = vec(mean(x_ts, dims=1)); x_centered = x_ts .- m1'; C0 = cov(x_centered); C0_inv = inv(C0)
    linear_score = zeros(num_steps, D)
    for i in 1:num_steps
        linear_score[i, :] = C0_inv * x_centered[i, :]
    end
    response_array = zeros(max_lag_index, D)
    response_array .+= -real.(ifft(fft(x_centered) .* ifft(linear_score))[1:max_lag_index, :])
    return response_array
end

"""
Creates interpolators for the base response functions `R_{i,1}(τ)`.
"""
function create_response_interpolators(R_base_raw::Matrix{Float64}, dt_raw::Float64)
    num_lags_raw, D = size(R_base_raw)
    lag_points_raw = 0.0:dt_raw:((num_lags_raw - 1) * dt_raw)
    
    # Create one interpolator for each base response function R_{i,1}(τ)
    R_base_interpolators = [
        linear_interpolation(lag_points_raw, R_base_raw[:, i], extrapolation_bc=Line())
        for i in 1:D
    ]
    
    return R_base_interpolators
end

"""
Computes the dot product u · Rᵢ(τ) for a periodic system.
Rᵢ(τ) is the response vector of mode i. Its j-th component is Rᵢⱼ(τ).
Due to periodicity, Rᵢⱼ(τ) = R_{base, i-j+1}(τ).
"""
@inline function compute_response_dot_product(u::SVector{D,Float64}, i::Int, τ::Float64, base_R_interpolators::Vector) where D
    val = 0.0
    for j in 1:D
        # Rᵢⱼ(τ) is given by the base response for index (i-j+1)
        base_idx = mod1(i - j + 1, D)
        val += u[j] * base_R_interpolators[base_idx](τ)
    end
    return val
end

"""
Computes the receptivity matrix M using interpolated base response functions.
"""
function compute_M_matrix_discrete(
    u::SVector,
    base_R_interpolators::Vector,      # Vector of D interpolators for R_{i,1}(τ)
    T_control::Float64,
    num_integration_points::Int = 1000
)
    D = length(u)
    N_OBS = D

    fine_lag_grid = range(0.0, stop=T_control, length=num_integration_points)
    
    # PART 1: Pre-calculate u · Rᵢ(τ) in parallel.
    # This is the most expensive part for large D, as each call to the helper
    # function has a loop of size D.
    scalar_vals_fine = ThreadsX.map(1:N_OBS) do i
        [compute_response_dot_product(u, i, τ, base_R_interpolators) for τ in fine_lag_grid]
    end

    # PART 2: Compute the M matrix elements in parallel.
    # With D=100, there are over 5000 elements to compute, making this worth parallelizing.
    M = Matrix{Float64}(undef, N_OBS, N_OBS)
    indices_to_compute = [(i, j) for i in 1:N_OBS for j in i:N_OBS]

    ThreadsX.foreach(indices_to_compute) do (i, j)
        # The work per-task is light, but the total number of tasks is large.
        integrand_values = scalar_vals_fine[i] .* scalar_vals_fine[j]
        M[i, j] = trapz(fine_lag_grid, integrand_values)
    end

    return Symmetric(M, :U)
end

"""
Computes the Cᵢⱼ matrices using interpolated base response functions.
"""
function compute_C_matrices_discrete(
    base_R_interpolators::Vector, 
    T_control::Float64,
    num_integration_points::Int = 1000
)
    D = length(base_R_interpolators)
    N_OBS = D
    fine_lag_grid = range(0.0, stop=T_control, length=num_integration_points)

    # Pre-calculate the response vectors Rᵢ(τ) on the fine grid
    R_vecs_fine = [
        [SVector{D}([base_R_interpolators[mod1(i - j + 1, D)](τ) for j in 1:D]) for τ in fine_lag_grid]
        for i in 1:N_OBS
    ]
    
    C_matrices = [Matrix{Float64}(undef, D, D) for _ in 1:N_OBS, _ in 1:N_OBS]

    ThreadsX.foreach(CartesianIndices((N_OBS, N_OBS))) do idx
        i, j = idx[1], idx[2]
        if i <= j
            integrand_matrix_values = [R_vecs_fine[i][k] * R_vecs_fine[j][k]' for k in 1:num_integration_points]
            integral_mat = trapz(fine_lag_grid, integrand_matrix_values)
            C_matrices[i, j] = integral_mat
            if i != j; C_matrices[j, i] = integral_mat'; end
        end
    end

    return C_matrices
end

"""
Creates an interpolator for the optimal signal f*(t) from base response functions.
"""
function create_f_star_interpolator(u, λ, base_R_interpolators, T, num_points=200)
    D = length(u)
    time_points = range(0.0, T, length=num_points)
    
    # Calculate f*(t) = Σᵢ λᵢ * (u · Rᵢ(T-t))
    f_star_discrete = zeros(num_points)
    for (k, t) in enumerate(time_points)
        lag = T - t
        for i in 1:D
            scalar_projection = compute_response_dot_product(SVector{D}(u), i, lag, base_R_interpolators)
            f_star_discrete[k] += λ[i] * scalar_projection
        end
    end
    
    return linear_interpolation(time_points, f_star_discrete, extrapolation_bc=0.0)
end

function create_flattop_gaussian_target_vector(
    D::Int, region_percentage::Float64, target_decrease::Float64; flatness_exponent::Int=4
)
    μ = (D + 1) / 2.0
    width_in_modes = D * clamp(region_percentage, 0.0, 1.0)
    σ = width_in_modes / 4.0 + 1e-9
    indices = 1:D
    z = @. abs((indices - μ) / σ)
    return @. target_decrease * exp(-(z^(2 * flatness_exponent)))
end

# ==========================================================================
# SECTION 3: PRE-COMPUTATION
# ==========================================================================

T_CONTROL = 1.0
N_OBS = D
delta_m_vec = create_flattop_gaussian_target_vector(D, 0.5, -0.2)

# --- 3.1 Pre-compute response functions and interpolators ---
println("\nPre-computing base response functions R_{i,1}(τ) (once)...")
@time R_base_raw = calculate_response_functions_fdt_periodic(x_timeseries, DT, T_CONTROL, D)

println("Creating base response function interpolators...")
# This now returns a vector of D interpolators
R_base_interpolators = create_response_interpolators(R_base_raw, DT)

println("Computing C-matrices using interpolators...")
C_matrices = compute_C_matrices_discrete(R_base_interpolators, T_CONTROL)

# --- 3.2 Define optimization constants ---
REGULARIZATION_ALPHA = 1e-7
MAX_ITERATIONS = 300
CONVERGENCE_TOL = 1e-10
STEP_SIZE = 0.0001

println("Pre-computation complete.")
##
# ==========================================================================
# SECTION 4: PARALLEL OPTIMIZATION SEARCH
# ==========================================================================

function find_optimal_u(
    u_initial::SVector{D, Float64},
    base_R_interpolators::Vector,
    C_mats::Array{<:Matrix, 2},
    delta_m::Vector{Float64},
    T::Float64,
    N::Int
) where D
    u_k = u_initial
    cost_history = Float64[]
    lambda_k = Vector{Float64}(undef, N)

    for k in 1:MAX_ITERATIONS
        M_matrix = compute_M_matrix_discrete(u_k, base_R_interpolators, T)
        M_reg = M_matrix + REGULARIZATION_ALPHA * I
        lambda_k = -(M_reg \ delta_m)
        cost = 0.5 * dot(lambda_k, M_matrix * lambda_k) + 0.5 * dot(delta_m, lambda_k)
        push!(cost_history, cost)

        Q_matrix = sum(lambda_k[i] * lambda_k[j] * C_mats[i,j] for i in 1:N, j in 1:N)
        eigen_decomp = eigen(Symmetric(Q_matrix))
        u_next_raw = SVector{D, Float64}(eigen_decomp.vectors[:, argmax(eigen_decomp.values)])

        if dot(u_k, u_next_raw) < 0; u_next_raw = -u_next_raw; end

        u_k_plus_1 = normalize((1 - STEP_SIZE) * u_k + STEP_SIZE * u_next_raw)
        change = 1.0 - abs(dot(u_k, u_k_plus_1))
        u_k = u_k_plus_1

        if change < CONVERGENCE_TOL; break; end
    end
    
    # Ensure signal starts positive by checking f*(0)
    # f*(0) = Σᵢ λᵢ (u · Rᵢ(T))
    f_at_zero = sum(lambda_k[i] * compute_response_dot_product(u_k, i, T, base_R_interpolators) for i in 1:N)
    if f_at_zero < 0
        u_k = -u_k
    end

    return (u_final=u_k, lambda_final=lambda_k, final_cost=last(cost_history), history=cost_history)
end

# --- 4.1 Define and run the parallel search ---
NUM_INITIAL_CONDITIONS = 16
println("\n--- Starting parallel search with $NUM_INITIAL_CONDITIONS initial conditions... ---")

initial_conditions = let
    rng = MersenneTwister(42)
    base_direction = normalize(SVector{D, Float64}(delta_m_vec))
    perturbation_strength = 0.001
    [normalize(base_direction + SVector{D,Float64}(randn(rng, D)) * perturbation_strength) for _ in 1:NUM_INITIAL_CONDITIONS]
end

results = ThreadsX.map(
    u_init -> find_optimal_u(
        u_init, R_base_interpolators, C_matrices, delta_m_vec, T_CONTROL, N_OBS
    ),
    initial_conditions
)

println("Parallel search complete.")

# ==========================================================================
# SECTION 5: ANALYSIS OF RESULTS
# ==========================================================================

sorted_results = sort(results, by = r -> r.final_cost)
best_result = sorted_results[1]
u_star = best_result.u_final
lambda_star = best_result.lambda_final
M_star = compute_M_matrix_discrete(u_star, R_base_interpolators, T_CONTROL)

println("\n--- Global Optimal Solution Found ---")
@printf "Optimal u* starts with: [%.4f, %.4f, %.4f, ...]\n" u_star[1] u_star[2] u_star[3]
@printf "Final Minimum Cost (Energy): %.6e\n" best_result.final_cost
@printf "Norm of error ||M*λ* + Δm||: %.4e\n" norm(M_star * lambda_star - delta_m_vec)
##

# --- 5.1 Sort all results by their final cost ---
sorted_results = sort(results, by = r -> r.final_cost)

# --- 5.2 Extract optimal solution and data for plotting ---
best_result = sorted_results[1]
u_star = best_result.u_final
lambda_star = best_result.lambda_final
optimal_cost_history = best_result.history
M_star = compute_M_matrix_discrete(u_star, R_base_interpolators, T_CONTROL)

println(norm(M_star * lambda_star + delta_m_vec))


plt1 = plot(optimal_cost_history)

plt2 = plot(delta_m_vec)
plt2 = plot!(.-M_star * lambda_star, label="M*λ*")

plot(plt1, plt2, layout=(2, 1), size=(800, 600), title="Cost Convergence and Target Deviation",
     xlabel="Iteration", ylabel="Cost / Deviation", legend=:topright, dpi=300)

# println(norm(M_star * lambda_star + delta_m_vec))

##
# ==========================================================================
# SECTION 7: ENSEMBLE VERIFICATION
# ==========================================================================
println("\n--- Verifying control protocol with an ensemble simulation... ---")

NUM_ENSEMBLE = 96000
f_optimal_func = create_f_star_interpolator(u_star, lambda_star, R_base_interpolators, T_CONTROL)

@inline function lorenz96_drift(x::SVector{D,Float64}, p) where D
    dxdt = MVector{D, Float64}(undef)
    for i in 1:D
        i_p1 = mod1(i + 1, D); i_m1 = mod1(i - 1, D); i_m2 = mod1(i - 2, D)
        dxdt[i] = (x[i_p1] - x[i_m2]) * x[i_m1] - x[i] + p.F
    end
    return SVector(dxdt)
end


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
target_mean = m1_0 + delta_m_vec # Note: the target is Δm, so target mean is m₀ + Δm
achieved_mean = m1_0 + (final_mean_controlled - m1_0) # The achieved mean state

println("Ensemble simulation complete.")

##
# ==========================================================================
# COMBINED PUBLICATION-READY FIGURE
# ==========================================================================
println("\nGenerating combined publication-ready figure...")

# Helper function for scientific notation
function scientific_notation(x, digits=2)
    if x == 0
        return "0.0"
    end
    exp = floor(Int, log10(abs(x)))
    mantissa = x / (10.0^exp)  # Use 10.0 to ensure floating point arithmetic
    if digits == 2
        return @sprintf "%.2f×10^%d" mantissa exp
    elseif digits == 3
        return @sprintf "%.3f×10^%d" mantissa exp
    else
        return @sprintf "%.2f×10^%d" mantissa exp
    end
end

# --- Panel 1: Mean States Comparison (Top, spanning full width) ---
p_mean_states = plot(
    1:D, m1_0, 
    label="Unperturbed Mean ⟨x⟩₀", 
    seriestype=:line, 
    marker=:circle, 
    lw=2.5, 
    ms=3,
    color=:blue,
    xlabel="Mode Index i", 
    ylabel="Mean Value", 
    title="Mean State Evolution",
    legend=:bottomright,
    grid=true,
    gridwidth=1,
    gridcolor=:gray,
    gridalpha=0.3,
    framestyle=:box,
    tickfontsize=10,
    labelfontsize=12,
    titlefontsize=14
)
plot!(p_mean_states, 
    1:D, target_mean, 
    label="Target Mean (⟨x⟩₀ + Δm)", 
    seriestype=:line, 
    marker=:square, 
    lw=2.5, 
    ms=3,
    ls=:dash,
    color=:red
)
plot!(p_mean_states, 
    1:D, final_mean_controlled, 
    seriestype=:line, 
    marker=:diamond, 
    lw=2.5, 
    ms=3,
    ls=:dot, 
    label="Achieved Mean (Ensemble)", 
    color=:green
)

# Add error quantification
rmse_error = sqrt(mean((final_mean_controlled - target_mean).^2))
max_error = maximum(abs.(final_mean_controlled - target_mean))
annotate!(p_mean_states, 
    D * 0.9, minimum(m1_0) + (maximum(target_mean) - minimum(m1_0)) * -1.4, 
    text("RMSE: $(round(rmse_error, digits=4))\nMax Error: $(round(max_error, digits=4))", 
         :left, 9, :darkgray)
)

# --- Panel 2: Optimal f*(t) Shapes (Bottom Left) ---
p_optimal_f = plot(
    title="Optimal Control Signals f*(t)", 
    xlabel="Time t", 
    ylabel="Signal Amplitude f*(t)", 
    legend=false,
    grid=true,
    gridwidth=1,
    gridcolor=:gray,
    gridalpha=0.3,
    framestyle=:box,
    tickfontsize=10,
    labelfontsize=12,
    titlefontsize=13
)

time_pts_plot = range(0, T_CONTROL, length=200)
colors = cgrad(:plasma, min(length(sorted_results), 16), categorical=true)

for i in 1:min(length(sorted_results), 1)
    res = sorted_results[i]
    f_interpolator = create_f_star_interpolator(res.u_final, res.lambda_final, R_base_interpolators, T_CONTROL)
    plot!(p_optimal_f, 
        time_pts_plot, 
        .-f_interpolator.(time_pts_plot), 
        lw=(i==1 ? 3 : 1.5), 
        color=colors[i], 
        alpha=(i==1 ? 1.0 : 0.6)
    )
end

# Highlight the optimal signal
best_f_interpolator = create_f_star_interpolator(u_star, lambda_star, R_base_interpolators, T_CONTROL)
plot!(p_optimal_f, 
    time_pts_plot, 
    .- best_f_interpolator.(time_pts_plot), 
    lw=4, 
    color=:black, 
    alpha=0.8,
    ls=:solid
)

# --- Panel 2b: Optimal Control Direction u* (Bottom Center) ---
p_control_direction = plot(
    1:D, .- u_star,
    title="Optimal Control Direction u*",
    xlabel="Mode Index i",
    ylabel="Control Amplitude",
    seriestype=:line,
    lw=4, 
    color=:black, 
    alpha=0.8,
    ls=:solid,
    ms=3,
    legend=false,
    grid=true,
    gridwidth=1,
    gridcolor=:gray,
    gridalpha=0.3,
    framestyle=:box,
    tickfontsize=10,
    labelfontsize=12,
    titlefontsize=13
)

# Add target comparison for reference
# plot!(p_control_direction, 
#     1:D, 
#     delta_m_vec, 
#     seriestype=:line, 
#     lw=2, 
#     ls=:dash, 
#     color=:red, 
#     alpha=0.7,
#     label="Scaled Target Δm"
# )

# --- Panel 3: Cost Convergence (Bottom Right) ---
p_cost_conv = plot(
    title="Optimization Convergence", 
    xlabel="Iteration", 
    ylabel="Cost (J)", 
    legend=false,
    grid=true,
    gridwidth=1,
    gridcolor=:gray,
    gridalpha=0.3,
    framestyle=:box,
    tickfontsize=10,
    labelfontsize=12,
    titlefontsize=13,
    yscale=:log10
)

for i in 1:min(length(sorted_results), 16)
    plot!(p_cost_conv, 
        abs.(sorted_results[i].history), 
        lw=(i==1 ? 3 : 1.5), 
        color=colors[i], 
        alpha=(i==1 ? 1.0 : 0.6)
    )
end

# Highlight the best convergence
plot!(p_cost_conv, 
    abs.(best_result.history), 
    lw=4, 
    color=:black, 
    alpha=0.8,
    ls=:solid
)

# Add convergence annotation
final_cost = abs(best_result.final_cost)
annotate!(p_cost_conv, 
    length(best_result.history) * 0.5, final_cost * 10, 
    text("Final Cost: $(scientific_notation(final_cost, 2))", 
         :left, 10, :gray)
)

# --- Create the combined figure with custom layout ---
combined_figure = plot(
    p_mean_states, p_optimal_f, p_control_direction, p_cost_conv,
    layout=@layout([A{0.6h}; B{0.4h} C{0.4h} D{0.4h}]),
    size=(1500, 1000),
    left_margin=8mm,
    bottom_margin=6mm,
    top_margin=4mm,
    right_margin=4mm,
    plot_title="Optimal Control of Lorenz-96 System (D=$D)",
    plot_titlefontsize=16,
    dpi=300
)

display(combined_figure)

println("Combined publication-ready figure generated successfully!")
savefig(combined_figure, "lorenz96_optimal_control.png")
println("Figure saved as lorenz96_optimal_control.png")