# ===========================================================================
# packages
# ===========================================================================

using LinearAlgebra
using SparseArrays
using KrylovKit
using GLMakie

# ===========================================================================
# control panel
# ===========================================================================

# grid parameters
const x_min = -1
const x_max = 1
const sampling_points = 101

# optimization parameters
const learning_rate = 10000.0
const max_iters = 20001
const tolerance = 1e-5

# 同倫退火參數（控制虛部關掉的速度）
# 可以選擇指數衰減率（例如 0.9995），讓它在 10000 步後變得非常小
const annealing_rate = 0.9995

# ===========================================================================
# initialization
# ===========================================================================

# grid
x = collect(range(-1, 1, sampling_points))
pop!(x)
dx = x[2] - x[1]
N = length(x)

# differential operator (Kinetic energy term)
D = spdiagm(-1 => ones(N-1), 0 => -2 * ones(N), 1 => ones(N-1))
D[1, N] = 1.0
D[N, 1] = 1.0
D = (-1 / dx^2) * D
# 轉為複數稀疏矩陣以配合複數運算
D = convert(SparseMatrixCSC{ComplexF64, Int}, D)

# target (psi0) - 保持為實數目標
psi0 = 1 .+ sin.(pi * x + cos.(3 * pi * x))
psi0 = (1 / sqrt(dot(psi0, psi0))) * psi0  # 歸一化

# 初始位能：分開儲存實部與虛部（皆為實數陣列）
V_R = zeros(Float64, N)
# V_I = zeros(Float64, N)
# V_I = randn(Float64, N) .* 1e-5
#V_I = ones(Float64, N) .* 1e-5
V_I = [abs(i+0.5) < 0.25 ? 1e-10 : 0 for i in x]

# 可觀測量（用於 GLMakie 動態繪圖）
V_R_obs = Observable(zeros(Float64, N))
V_I_obs = Observable(zeros(Float64, N))

final_psi_R_obs = Observable(zeros(Float64, N))
final_psi_I_obs = Observable(zeros(Float64, N))

println("Optimization (Complex Potential + Annealing) starts...")
println("--------------------------------------------------")

# ===========================================================================
# visualization
# ===========================================================================

fig = Figure(size = (1000, 450))

# 左圖：波函數（實部與虛部）
ax1 = Axis(fig[1, 1], title = "Wave Function (ψ)", xlabel = "x")
lines!(ax1, x, psi0, label = "Target ψ0", color = :black, linestyle = :dash, linewidth = 2)
lines!(ax1, x, final_psi_R_obs, label = "Optimized Re(ψ)", color = :blue)
lines!(ax1, x, final_psi_I_obs, label = "Optimized Im(ψ)", color = :cyan)
axislegend(ax1)

# 右圖：位能（實部與虛部）
ax2 = Axis(fig[1, 2], limits = (-1, 1, -100, 70), title = "Potential (V)", xlabel = "x")
lines!(ax2, x, V_R_obs, label = "Re(V) - Real Physical V", color = :red, linewidth = 2)
lines!(ax2, x, V_I_obs, label = "Im(V) - Workspace Attractor", color = :purple)
axislegend(ax2)

display(fig)

# ===========================================================================
# optimization loop
# ===========================================================================

for iter = 1:max_iters

    global V_R, V_I
    
    # 組合出當前的複數位能 V
    V = V_R .+ 1im .* V_I
    
    # 構造複數哈密頓矩陣 A (A 變為非自伴矩陣，因為有虛部位能)
    A = D + spdiagm(0 => V)
    
    # 求解特徵值問題（找最接近實數、能量最低或特定性質的特徵值，這裡仍用 :SR 尋找最左邊/小實部的特徵值）
    eigenvalues, eigenvectors, info = eigsolve(A, N, 1, :SR, tol=1e-8)
    
    E = eigenvalues[1]        # 此時 E 也是複數
    psi = eigenvectors[1]     # psi 也是複數偏振波函數
    
    # 鎖定相位：消除整體複數常數相位（類似舊 code 的符號校正，確保與實數 psi0 同相）
    # 我們讓 psi 的整體相位與 psi0 的投影方向對齊
    phase_factor = dot(psi0, psi)
    psi = psi .* (conj(phase_factor) / abs(phase_factor))
    
    # --- (C) 計算當前誤差 g 與狀態偏微分 gpsi ---
    # 複數優化目標函數： g = ∫ |ψ(x) - ψ0(x)|^2 dx
    gpsi_diff = psi .- psi0
    g = dot(gpsi_diff, gpsi_diff) * dx  # 這裡 dot 在 Julia 中自帶前項共軛，即 ∑ (ψ - ψ0)*(ψ - ψ0)
    
    # 計算複數 Wirtinger 微分： ∂g/∂ψ = (ψ - ψ0)* dx
    # 伴隨方程右側光源通常使用 2 * (psi - psi0) * dx
    gpsi = gpsi_diff .* (2 * dx)
    
    # 動態打印與畫布更新
    if iter % 200 == 1 || iter == max_iters
        println("Iteration $(iter): 誤差 g = $(round(real(g), digits=6)), 能量 E = $(round(real(E), digits=4)) + $(round(imag(E), digits=4))i")
        final_psi_R_obs[] = real.(psi)
        final_psi_I_obs[] = imag.(psi)
        V_R_obs[] = V_R
        V_I_obs[] = V_I
    end
    
    # 當誤差低於容忍度，且虛部已經幾乎被退火關閉時，才算成功收斂
    if real(g) < tolerance && maximum(abs.(V_I)) < 1e-4
        println("【成功收斂】在第 $(iter) 代達到目標誤差且虛部成功卸載！")
        break
    end
    
    # --- (D) 伴隨方程求解 (Adjoint Solver) ---
    # 對於複數系統（特別是非自伴矩陣），伴隨變數法的算子需要取共軛轉置 A^H
    # 投影算子定義： P(y) = y - psi * (psi^H * y)
    P = y -> y .- psi .* dot(psi, y)
    
    # 伴隨方程算子： (A - E * I)^H = A^H - conj(E) * I
    A_shifted_adjoint = A' - spdiagm(0 => fill(conj(E), N))
    rhs = P(gpsi)
    
    # 求解伴隨方程： (A^H - E^* I) λ = P(g_ψ)
    lambda, info_linsolve = linsolve(A_shifted_adjoint, rhs; tol=1e-6)
    lambda = P(lambda)
    
    # --- (E) 計算梯度 (Wirtinger Calculus) ---
    # 根據數學推導，g 對實部 V_R 與虛部 V_I 的梯度分別為：
    # ⚠️ 注意：此處 lambda 為 A^H 的解，對應公式推導：
    gp_R = -real.(conj.(lambda) .* psi)
    gp_I = -imag.(conj.(lambda) .* psi)
    
    # --- (F) 更新設計參數並執行「同倫退火衰減」 ---
    # 1. 梯度的常規更新
    V_R .= V_R .- learning_rate .* gp_R
    V_I .= V_I .- learning_rate .* gp_I
    
    # 2. 強制退火：每步將虛部乘上衰減係數，使其隨著時間慢慢關閉
    V_I .= V_I .* annealing_rate
end

println("--------------------------------------------------")
println("優化完成！")