%% main_fit.m
% Nonlinear fit: estimate [WN, WE, b, s, q] from measured data
% Requires Optimization Toolbox for lsqnonlin (fallback included below)

clear; clc;

%% -----------------------------
% 1) LOAD / DEFINE YOUR DATA
% -----------------------------
% You will replace these with your real arrays (same length N):
% psi_deg  : heading (deg)
% phi_deg  : ground track (deg)
% VG_kt    : GPS ground speed magnitude (kt)
% VIAS_kt  : IAS (kt)
% delta    : Pa/P0 (dimensionless)
% sigma    : rho/rho0 (dimensionless)

data.psi_deg  = [];   % e.g. [0; 10; 20; ...]
data.phi_deg  = [];   % same length as psi_deg
data.VG_kt    = [];   % same length
data.VIAS_kt  = [];   % same length
data.delta    = [];   % same length
data.sigma    = [];   % same length

% Quick sanity check
N = numel(data.psi_deg);
assert(all([numel(data.phi_deg), numel(data.VG_kt), numel(data.VIAS_kt), ...
            numel(data.delta), numel(data.sigma)] == N), "Data vectors must be same length.");
assert(N >= 10, "Give me at least ~10 points; 30+ is better.");

%% -----------------------------
% 2) CHOOSE ERROR MODEL DEGREE
% -----------------------------
% deg = 0 -> ΔV = b
% deg = 1 -> ΔV = b + s*VIAS
% deg = 2 -> ΔV = b + s*VIAS + q*VIAS^2
deg = 2;

%% -----------------------------
% 3) INITIAL GUESS (theta0)
% -----------------------------
% theta = [WN, WE, b, s, q] but depending on deg, trailing params unused
WN0 = 0; WE0 = 0;
b0  = 0;
s0  = 0;
q0  = 0;

theta0 = [WN0; WE0; b0; s0; q0];

%% -----------------------------
% 4) OPTIONAL BOUNDS (helps stability)
% -----------------------------
% You can widen later.
lb = [-80; -80; -20; -0.2; -1e-3];
ub = [ 80;  80;  20;  0.2;  1e-3];

%% -----------------------------
% 5) RUN NONLINEAR LSQ
% -----------------------------
use_bounds = true;

opts = optimoptions("lsqnonlin", ...
    "Display","iter", ...
    "MaxFunctionEvaluations", 2e5, ...
    "MaxIterations", 400, ...
    "FunctionTolerance", 1e-10, ...
    "StepTolerance", 1e-10);

resfun = @(th) residual_vec(th, data, deg);

if exist("lsqnonlin","file") == 2
    if use_bounds
        [theta_hat, res, ~, exitflag, output] = lsqnonlin(resfun, theta0, lb, ub, opts);
    else
        [theta_hat, res, ~, exitflag, output] = lsqnonlin(resfun, theta0, [], [], opts);
    end
else
    % Fallback (no Optimization Toolbox): fminsearch on RSS
    warning("lsqnonlin not found. Using fminsearch fallback (slower/less robust).");
    rssfun = @(th) sum(resfun(th).^2);
    theta_hat = fminsearch(rssfun, theta0);
    res = resfun(theta_hat);
    exitflag = NaN; output = struct();
end

%% -----------------------------
% 6) PRINT RESULTS
% -----------------------------
WN = theta_hat(1);
WE = theta_hat(2);
b  = theta_hat(3);
s  = theta_hat(4);
q  = theta_hat(5);

fprintf("\n--- ESTIMATED PARAMETERS ---\n");
fprintf("WN (kt): %.4f\n", WN);
fprintf("WE (kt): %.4f\n", WE);
fprintf("b  (kt): %.4f\n", b);
fprintf("s  (-) : %.6f\n", s);
fprintf("q  (1/kt): %.8e\n", q);
fprintf("----------------------------\n");

%% -----------------------------
% 7) AIC (model selection)
% -----------------------------
% n = number of residual elements (2N)
n = numel(res);
RSS = sum(res.^2);

% k = number of active parameters
% always WN,WE + (deg+1) for b,s,q...  (deg=0 => b only)
k = 2 + (deg + 1);

AIC = 2*k + n*log(RSS/n);
fprintf("RSS: %.6f | n(res): %d | k: %d | AIC: %.4f\n", RSS, n, k, AIC);

%% (Optional) Quick residual norm check
fprintf("RMSE per residual component: %.4f\n", sqrt(RSS/n));



function r = residual_vec(theta, data, deg)
% residual_vec
% theta = [WN, WE, b, s, q]
% deg selects which terms are active in ΔV(VIAS)

WN = theta(1);
WE = theta(2);

b = theta(3);
s = theta(4);
q = theta(5);

psi = deg2rad(data.psi_deg);
phi = deg2rad(data.phi_deg);

VIAS = data.VIAS_kt;
VG   = data.VG_kt;

delta = data.delta;
sigma = data.sigma;

% ΔV(VIAS)
switch deg
    case 0
        dV = b * ones(size(VIAS));
    case 1
        dV = b + s.*VIAS;
    case 2
        dV = b + s.*VIAS + q.*(VIAS.^2);
    otherwise
        error("deg must be 0, 1, or 2");
end

VC = VIAS + dV; % corrected CAS proxy (your model)

% Full nonlinear TAS from IAS/CAS using delta, sigma
VT = cas_to_tas_full(VC, delta, sigma);

% Build residuals (2 per sample)
% East/North convention:
% East component = V*sin(angle), North component = V*cos(angle)
VG_E = VG .* sin(phi);
VG_N = VG .* cos(phi);

VT_E = VT .* sin(psi);
VT_N = VT .* cos(psi);

% Model: VG_vec = VT_vec + W_vec  => residual = measured - model
rE = VG_E - (VT_E + WE);
rN = VG_N - (VT_N + WN);

r = [rN; rE];  % stack (order doesn't matter as long as consistent)
end



function VT = cas_to_tas_full(VC, delta, sigma)
% cas_to_tas_full
% Input:
%   VC    : Calibrated Airspeed (kt)  (we treat your corrected speed as CAS)
%   delta : Pa/P0 (dimensionless)
%   sigma : rho/rho0 (dimensionless)
% Output:
%   VT    : True Airspeed (kt)

% Constants (as in your equation)
a0 = 661.4786;  % speed of sound at sea level in knots (per your formula)
K  = 1479.1;    % constant from your EAS formula

% CAS -> EAS (Boeing-style)
% This is the commonly used form:
%   q_c/P0 = ( (1 + 0.2*(VC/a0)^2)^(7/2) - 1 )
%   q_c/P  = (1/delta) * (q_c/P0)
%   VE = K * sqrt( delta * ( ( (q_c/P) + 1 )^(2/7) - 1 ) )
%
% NOTE: If your exact equation differs, we will edit only these 3 lines.
qc_over_P0 = (1 + 0.2*(VC./a0).^2).^(7/2) - 1;
qc_over_P  = (1./delta) .* qc_over_P0;
VE = K .* sqrt( delta .* ( (qc_over_P + 1).^(2/7) - 1 ) );

% EAS -> TAS
VT = VE ./ sqrt(sigma);
end