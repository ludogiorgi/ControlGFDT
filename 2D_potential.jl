# --------------------------------------------------------------------------
# Optimal Control with Spatially Uniform Forcing
# --------------------------------------------------------------------------
# This script finds the optimal control direction u* by performing a parallel
# search over multiple initial conditions, sorts the results, and generates
# a comprehensive multi-panel figure for analysis.
# --------------------------------------------------------------------------

using Plots
using Statistics
using LinearAlgebra
using LaTeXStrings
using StaticArrays
using Printf
using Random
using QuadGK
using ThreadsX
using StatsBase
using Measures
using ProgressBars

# ==========================================================================
# SECTION 1: CORE NUMERICAL AND UTILITY FUNCTIONS
# ==========================================================================
function create_linear_interpolator(R_data::Matrix{Float64}, dt::Float64)
    num_lags, D = size(R_data)
    time_points = 0.0:dt:((num_lags - 1) * dt)
    return function(τ::Float64)
        if τ <= 0.0; return SVector{D,Float64}(R_data[1, :]); end
        if τ >= time_points[end]; return SVector{D,Float64}(R_data[end, :]); end
        idx = searchsortedlast(time_points, τ)
        if idx == 0 || idx >= num_lags; return SVector{D,Float64}(R_data[clamp(idx, 1, num_lags), :]); end
        t1, t2 = time_points[idx], time_points[idx+1]
        R1, R2 = SVector{D,Float64}(R_data[idx, :]), SVector{D,Float64}(R_data[idx+1, :])
        return R1 + (R2 - R1) * ((τ - t1) / (t2 - t1))
    end
end

function f_star(t::Float64, T::Float64, u::SVector, R_interpolators::Vector, λ::Vector)
    if t < 0 || t > T; return 0.0; end
    τ = T - t
    result = 0.0
    for i in 1:length(λ)
        result += λ[i] * dot(u, R_interpolators[i](τ))
    end
    return result
end

function compute_M_matrix(u::SVector, R_interpolators::Vector, T::Float64, N_OBS::Int)
    M = Matrix{Float64}(undef, N_OBS, N_OBS)
    # This can be parallelized, but for small N_OBS, the overhead might not be worth it.
    # Sticking with serial computation here for simplicity in the inner loop.
    for i in 1:N_OBS, j in i:N_OBS
        integrand(t) = dot(u, R_interpolators[i](T - t)) * dot(u, R_interpolators[j](T - t))
        integral_val, _ = quadgk(integrand, 0, T, rtol=1e-8)
        M[i, j] = integral_val
        if i != j; M[j, i] = integral_val; end
    end
    return M
end

function compute_C_matrices(R_interpolators::Vector, T::Float64, N_OBS::Int, D::Int)
    C_matrices = [Matrix{Float64}(undef, D, D) for _ in 1:N_OBS, _ in 1:N_OBS]
    ThreadsX.foreach(CartesianIndices((N_OBS, N_OBS))) do idx
        i, j = idx[1], idx[2]
        if i <= j
            integrand_matrix(t) = R_interpolators[i](T - t) * R_interpolators[j](T - t)'
            integral_mat, _ = quadgk(integrand_matrix, 0, T, rtol=1e-8)
            C_matrices[i, j] = integral_mat
            if i != j; C_matrices[j, i] = integral_mat'; end
        end
    end
    return C_matrices
end

# ==========================================================================
# SECTION 2: PHYSICAL SYSTEM DEFINITION & SIMULATION
# ==========================================================================
const D = 2
const σ = 0.5
const MODEL_PARAMS = (a1=-0.3, b1=-0.2, c1=0.1, F1=0.6, a2=-0.12, b2=-0.12, c2=0.08, F2=0.5, d=0.3)

@inline drift(x::SVector{2,Float64}, p) = SVector(- (p.c1*x[1]^3 - p.b1*x[1]^2 - p.a1*x[1] - p.F1 + p.d*x[2]), - (p.c2*x[2]^3 - p.b2*x[2]^2 - p.a2*x[2] - p.F2 + p.d*x[1]))

function simulate_sde_2d(dt, T_sim, σ, p)
    num_steps = round(Int, T_sim / dt)
    x_ts = Matrix{Float64}(undef, num_steps, 2)
    x_prev = SVector(0.0, 0.0)
    x_ts[1,:] .= x_prev
    sqrt_dt_σ = sqrt(dt) * σ
    rng = MersenneTwister(123)
    for i in 2:num_steps
        noise_vec = SVector{2,Float64}(randn(rng), randn(rng))
        x_new = x_prev + drift(x_prev, p) * dt + noise_vec * sqrt_dt_σ
        x_ts[i,:] .= x_new
        x_prev = x_new
    end
    return x_ts
end

function calculate_vector_response_function_fft(A_func, x_ts, dt, max_lag_T, D, p, σ)
    score_func(x) = (2.0 / σ^2) * drift(x, p)
    max_lag_steps = round(Int, max_lag_T / dt)
    num_points = size(x_ts, 1)
    A_vals = [A_func(SVector{2,Float64}(x_ts[i,:])) for i in 1:num_points]
    s_vals = Matrix{Float64}(undef, num_points, D)
    ThreadsX.foreach(1:num_points) do i
        s_vals[i, :] = score_func(SVector{2,Float64}(x_ts[i, :]))
    end
    R_A = Matrix{Float64}(undef, max_lag_steps + 1, D)
    lags = 0:max_lag_steps
    for d in 1:D
        R_A[:, d] = crosscor(A_vals, s_vals[:, d], lags, demean=false)
    end
    return R_A
end

# ==========================================================================
# SECTION 3: PRE-COMPUTATION
# ==========================================================================

# --- 3.1 System Characterization ---
const DT = 0.1
const T_SIM = 1_000_000.0
const T_CONTROL = 5.0

println("Simulating unperturbed 2D system...")
const x_timeseries = simulate_sde_2d(DT, T_SIM, σ, MODEL_PARAMS)
const m1_0 = vec(mean(x_timeseries, dims=1))

# --- 3.2 Define Control Problem ---
const observables = [
    x -> (x[1] - m1_0[1]),
    x -> (x[2] - m1_0[2])
]
const N_OBS = length(observables)
const delta_m_vec = [-0.1 * m1_0[1], -0.1 * m1_0[2]]

# --- 3.3 Pre-compute constant data structures ---
println("\nPre-computing response functions and C-matrices (once)...")
const R_functions_raw = [calculate_vector_response_function_fft(A, x_timeseries, DT, T_CONTROL, D, MODEL_PARAMS, σ) for A in observables]
const R_interpolators = [create_linear_interpolator(R_func, DT) for R_func in R_functions_raw]
const C_matrices = compute_C_matrices(R_interpolators, T_CONTROL, N_OBS, D)

# --- 3.4 Define optimization constants ---
const REGULARIZATION_ALPHA = 1e-7
const MAX_ITERATIONS = 50
const CONVERGENCE_TOL = 1e-8
const STEP_SIZE = 0.05

println("Pre-computation complete.")

# ==========================================================================
# SECTION 4: PARALLEL OPTIMIZATION SEARCH
# ==========================================================================

"""
    find_optimal_u(...)

Runs the iterative optimization for a single initial condition `u_initial`.
Returns all necessary information for later analysis.
"""
function find_optimal_u(
    u_initial::SVector{D, Float64},
    R_interp::Vector,
    C_mats::Array{Matrix{Float64}, 2},
    delta_m::Vector{Float64},
    T::Float64,
    N::Int
)
    u_k = u_initial
    cost_history = Float64[]
    lambda_k = Vector{Float64}(undef, N)

    for k in 1:MAX_ITERATIONS
        M_matrix = compute_M_matrix(u_k, R_interp, T, N)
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
        
        if change < CONVERGENCE_TOL
            break
        end
    end

    # Enforce sign convention: f*(0) >= 0
    f_at_zero = sum(lambda_k[i] * dot(u_k, R_interp[i](T)) for i in 1:N)
    if f_at_zero < 0
        u_k = -u_k
    end
    
    # Return final u, final λ, final cost, and the full history
    return (u_final=u_k, lambda_final=lambda_k, final_cost=last(cost_history), history=cost_history)
end

# --- 4.1 Define and run the parallel search ---
const NUM_INITIAL_CONDITIONS = 16 # Can be increased for a more thorough search
println("\n--- Starting parallel search with $NUM_INITIAL_CONDITIONS initial conditions... ---")

initial_angles = range(0, 2π, length=NUM_INITIAL_CONDITIONS+1)[1:end-1]
initial_conditions = [SVector{D, Float64}(cos(θ), sin(θ)) for θ in initial_angles]

results = ThreadsX.map(
    u_init -> find_optimal_u(u_init, R_interpolators, C_matrices, delta_m_vec, T_CONTROL, N_OBS),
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

println("\n--- Global Optimal Solution Found ---")
@printf "Optimal u* = [%.6f, %.6f]\n" u_star[1] u_star[2]
@printf "Final Minimum Cost (Energy): %.6e\n" best_result.final_cost
##
# ==========================================================================
# SECTION 6: PLOTTING
# ==========================================================================
println("\nGenerating final multi-panel figure...")

gr()
# --- Panel 1,1: Unperturbed System Mean State ---
p11 = bar(
    1:D,
    m1_0,
    title="Unperturbed Mean State ⟨x⟩₀",
    xlabel="Mode Index i",
    ylabel="Mean Value",
    legend=false,
    linecolor=:auto
)

# --- Panel 1,2: Optimal Control Direction u* ---
p12 = bar(
    1:D,
    u_star,
    title="Optimal Control Direction u*",
    xlabel="Mode Index i",
    ylabel="Component Value",
    legend=false,
    linecolor=:auto
)
plot!(p12, 1:D, delta_m_vec,
    seriestype=:line,
    linewidth=3,
    color=:red,
    marker=:circle,
    markersize=4,
    label="Target Δm")

# --- Panel 2,1: Top N Optimal f(t) Shapes ---
N_TO_PLOT = 16
time_pts = 0:DT:T_CONTROL
p21 = plot(
    title="Optimal f*(t) Shapes",
    xlabel="Time t",
    ylabel="Amplitude f*(t)"
)
# Use a color gradient to distinguish lines by their final cost rank
colors = cgrad(:viridis, N_TO_PLOT, categorical=true)
for i in 1:min(N_TO_PLOT, length(sorted_results))
    res = sorted_results[i]
    f_optimal_signal = [f_star(t, T_CONTROL, res.u_final, R_interpolators, res.lambda_final) for t in time_pts]
    lw_val = i == 1 ? 3 : 1.5  # Use lw=3 for first curve, 1.5 for others
    plot!(p21, time_pts, f_optimal_signal, label="Rank $i", lw=lw_val, color=colors[i], legend=false, alpha=0.8)
end

# --- Panel 2,2: Cost Convergence for Top N Runs ---
p22 = plot(
    title="Cost Convergence",
    xlabel="Iteration",
    ylabel="Cost (Energy)",
    yaxis=:log10, # Use a log scale for better visualization
)
for i in 1:min(N_TO_PLOT, length(sorted_results))
    res = sorted_results[i]
    lw_val = i == 1 ? 5 : 1.5  # Use lw=3 for first curve, 1.5 for others
    plot!(p22, res.history, label="Rank $i", lw=lw_val, color=colors[i], legend=false, alpha=0.8)
end


# --- Combine all panels into a single figure ---
final_figure = plot(
    p11, p12, p21, p22,
    layout = @layout([A B; C D]),
    size=(1200, 900),
    left_margin=5mm,
    bottom_margin=5mm,
    plot_title="Optimal Control Analysis for Lorenz '96 (D=$D)",
    dpi=300
)

#savefig(final_figure, "lorenz96_optimal_control_analysis.png")

display(final_figure)

##
# ==========================================================================
# SECTION 7: ENSEMBLE VERIFICATION
# ==========================================================================

"""
Simulates a single trajectory of the controlled stochastic 2D system.
Returns the final state of the trajectory.
"""
function simulate_sde_2d_controlled(x_initial, dt, T_control, σ, p, u_control, f_control_func)
    num_steps = round(Int, T_control / dt)
    x_prev = SVector{D, Float64}(x_initial)
    sqrt_dt_σ = sqrt(dt) * σ
    rng = MersenneTwister() # Use a different seed for each run

    for i in 1:num_steps
        t = (i - 1) * dt
        control_force = u_control * f_control_func(t)

        noise_vec = SVector{D, Float64}(randn(rng, D)...)
        drift_term = drift(x_prev, p) + control_force

        x_new = x_prev + drift_term * dt + noise_vec * sqrt_dt_σ
        x_prev = x_new
    end
    return x_prev # Return only the final state
end

println("\n--- Verifying control protocol with an ensemble simulation... ---")

# --- 7.1 Setup the controlled simulation ---
NUM_ENSEMBLE = 4096 # Number of trajectories to simulate

# Create the optimal temporal signal function f*(t)
f_optimal_func(t) = f_star(t, T_CONTROL, u_star, R_interpolators, lambda_star)

# --- 7.2 Run the ensemble ---
# Sample initial conditions from the long unperturbed run to ensure they are on the attractor
initial_ensemble_indices = rand(1:size(x_timeseries, 1), NUM_ENSEMBLE)
initial_conditions_ensemble = [x_timeseries[i, :] for i in initial_ensemble_indices]

# Store the final states of all trajectories
final_states_ensemble = Matrix{Float64}(undef, NUM_ENSEMBLE, D)

# Use multithreading for the ensemble with a progress bar
pbar = ProgressBar(1:NUM_ENSEMBLE)
Threads.@threads for i in pbar
    final_states_ensemble[i, :] = simulate_sde_2d_controlled(
        initial_conditions_ensemble[i],
        DT, # Use the simulation timestep
        T_CONTROL,
        σ,
        MODEL_PARAMS,
        u_star,
        f_optimal_func
    )
end

# --- 7.3 Calculate final statistics ---
final_mean_controlled = vec(mean(final_states_ensemble, dims=1))
target_mean = m1_0 + delta_m_vec


println("Ensemble simulation complete.")

# --- 7.4 Plot verification results ---
categories = ["x₁", "x₂"]
p_verification = bar(
    categories,
    hcat(m1_0, final_mean_controlled, target_mean), # hcat creates the necessary matrix
    labels=["Initial Mean" "Achieved Mean" "Target Mean"],
    title="Control Verification: Mean State Comparison",
    ylabel="Mean Value",
    bar_position=:dodge,
    size=(800, 500),
    legend=:outertopright
)

display(p_verification)