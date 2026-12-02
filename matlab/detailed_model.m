%% detailed_model.m
% Detailed physical validation models for the appendix.
%
% The script produces four figures:
%   fig_wind_power_curve.png
%   fig_battery_detailed.png
%   fig_sc_detailed.png
%   fig_detailed_validation.png
%
% The reduced-order energy-flow model used in the main paper is compared with
% a Rint battery model and an RC supercapacitor model over a short window of
% Case 2.  The detailed models are used only for validation; the system-level
% conclusions are drawn from the reduced-order model.

clear; clc; close all;

outdir = fullfile('..','figures');
if ~exist(outdir,'dir'); mkdir(outdir); end

set(groot,'defaultAxesFontSize',10);
set(groot,'defaultLineLineWidth',1.3);

%% ----------------------------------------------------------------------
% 1. Wind turbine power curve
% -----------------------------------------------------------------------
v = (0:0.2:25).';
Pw = turbine_power(v, 2.0e6, 3.0, 12.0, 25.0);
f = figure('Position',[80 80 720 420]);
plot(v, Pw/1e3, 'b'); grid on;
xlabel('Hub-height wind speed (m/s)');
ylabel('Electrical power (kW)');
title('Lumped wind turbine power curve, 2 MW rated');
xline(3,'k--','Cut-in'); xline(12,'k--','Rated'); xline(25,'k--','Cut-out');
ylim([0 2200]);
theme(f,'light'); drawnow;
exportgraphics(f, fullfile(outdir,'fig_wind_power_curve.png'),'Resolution',200);
close(f);

%% ----------------------------------------------------------------------
% 2. Battery Rint model under a 300 kW discharge/charge pulse
% -----------------------------------------------------------------------
dt = 1.0;
t = (0:dt:180).';
P = zeros(size(t));
P(t>=0 & t<60) = 300e3;
P(t>=60 & t<120) = -300e3;
QAh = 600e3/550;          % lumped 600 kWh pack at about 550 V
R0 = 0.05;                % ohm
soc0 = 0.50;
[Vt_b, I_b, soc_b, loss_b] = battery_rint(P, soc0, QAh, R0, dt);

f = figure('Position',[80 60 1000 720]);
subplot(3,1,1);
plot(t/60, P/1e3, 'k', t/60, Vt_b.*I_b/1e3, 'b--'); grid on;
ylabel('Power (kW)'); legend('Command','Delivered','Location','best');
title('Battery Rint model, 300 kW discharge then charge');
subplot(3,1,2);
plot(t/60, Vt_b, 'b', t/60, I_b, 'r'); grid on;
ylabel('Voltage (V) / Current (A)');
legend('Terminal voltage','Current','Location','best');
subplot(3,1,3);
plot(t/60, 100*soc_b, 'b', t/60, cumsum(loss_b)*dt/3.6e6, 'r--'); grid on;
ylabel('SoC (%) / Loss (kWh)'); xlabel('Time (min)');
legend('SoC','Cumulative loss','Location','best');
theme(f,'light'); drawnow;
exportgraphics(f, fullfile(outdir,'fig_battery_detailed.png'),'Resolution',200);
close(f);

%% ----------------------------------------------------------------------
% 3. Supercapacitor RC model under a 300 kW discharge/charge pulse
% -----------------------------------------------------------------------
Csc = 120; Vmax = 600; Vmin = 350; ESR = 0.02;
V0 = 550;
Psc = zeros(size(t));
Psc(t>=0 & t<10) = 300e3;
Psc(t>=10 & t<20) = -300e3;
[Vt_s, I_s, soc_s, loss_s] = sc_rc(Psc, V0, Csc, ESR, Vmax, Vmin, dt);

f = figure('Position',[80 60 1000 720]);
subplot(3,1,1);
plot(t/60, Psc/1e3, 'k', t/60, Vt_s.*I_s/1e3, 'b--'); grid on;
ylabel('Power (kW)'); legend('Command','Delivered','Location','best');
title('Supercapacitor RC model, 300 kW discharge then charge');
subplot(3,1,2);
plot(t/60, Vt_s, 'b', t/60, I_s, 'r'); grid on;
ylabel('Voltage (V) / Current (A)');
legend('Terminal voltage','Current','Location','best');
subplot(3,1,3);
plot(t/60, 100*soc_s, 'b', t/60, cumsum(loss_s)*dt/3.6e6, 'r--'); grid on;
ylabel('SoC (%) / Loss (kWh)'); xlabel('Time (min)');
legend('SoC','Cumulative loss','Location','best');
theme(f,'light'); drawnow;
exportgraphics(f, fullfile(outdir,'fig_sc_detailed.png'),'Resolution',200);
close(f);

%% ----------------------------------------------------------------------
% 4. Detailed versus reduced-order comparison over the Case 2 event
% -----------------------------------------------------------------------
S = load(fullfile('..','data','simulink_results.mat'));
out = S.out;
t_sim = out.pb.time;
pb_cmd = squeeze(out.pb.signals.values);
psc_cmd = squeeze(out.psc.signals.values);
socb_sim = squeeze(out.socb.signals.values);
socsc_sim = squeeze(out.socsc.signals.values);

win = t_sim >= 11.90*3600 & t_sim <= 12.20*3600;
tw = t_sim(win);
pbw = pb_cmd(win);
pscw = psc_cmd(win);
socb0 = socb_sim(find(win,1,'first'));
socsc0 = socsc_sim(find(win,1,'first'));

[Vt_bw, I_bw, soc_bw, loss_bw] = battery_rint(pbw*1e3, socb0, QAh, R0, 1.0);
Emax_sc = 0.5*Csc*Vmax^2/3.6e6;
Vsc0 = sqrt(2*socsc0*Emax_sc*3.6e6/Csc);
[Vt_sw, I_sw, soc_sw, loss_sw] = sc_rc(pscw*1e3, Vsc0, Csc, ESR, Vmax, Vmin, 1.0);

P_b_del = Vt_bw.*I_bw/1e3;
P_sc_del = Vt_sw.*I_sw/1e3;
loss_b_kwh = cumsum(loss_bw)/3.6e6;
loss_sc_kwh = cumsum(loss_sw)/3.6e6;

% Constant-efficiency equivalent losses over the same window.
eta = 0.95;
loss_b_const = (1-eta)*cumsum(abs(pbw))/3600;
loss_sc_const = (1-eta)*cumsum(abs(pscw))/3600;

f = figure('Position',[60 40 1100 820]);
subplot(3,1,1);
plot(tw/3600, pbw, 'b', tw/3600, pscw, 'r'); grid on;
ylabel('Commanded power (kW)');
legend('Battery','Supercapacitor','Location','best');
title('Case 2, detailed validation of the energy-bucket approximation');
subplot(3,1,2);
plot(tw/3600, Vt_bw, 'b', tw/3600, Vt_sw, 'r'); grid on;
ylabel('Storage terminal voltage (V)');
legend('Battery','Supercapacitor','Location','best');
subplot(3,1,3);
plot(tw/3600, loss_b_kwh, 'b', tw/3600, loss_b_const, 'b--', ...
     tw/3600, loss_sc_kwh, 'r', tw/3600, loss_sc_const, 'r--'); grid on;
ylabel('Cumulative loss (kWh)'); xlabel('Time (h)');
legend('Battery detailed','Battery constant eta', ...
       'SC detailed','SC constant eta','Location','best');
theme(f,'light'); drawnow;
exportgraphics(f, fullfile(outdir,'fig_detailed_validation.png'),'Resolution',200);
close(f);

fprintf('Battery pulse round-trip loss: %.3f kWh\n', ...
    sum(loss_b(t>=0 & t<120))*dt/3.6e6);
fprintf('SC pulse loss: %.4f kWh\n', sum(loss_s)*dt/3.6e6);
fprintf('Detailed battery loss in window: %.4f kWh\n', loss_b_kwh(end));
fprintf('Constant-eta battery loss in window: %.4f kWh\n', loss_b_const(end));
fprintf('Detailed SC loss in window: %.4f kWh\n', loss_sc_kwh(end));
fprintf('Constant-eta SC loss in window: %.4f kWh\n', loss_sc_const(end));

%% ----------------------------------------------------------------------
% Local functions
% -----------------------------------------------------------------------
function P = turbine_power(v, Prated, vci, vr, vco)
    % Simple power curve with a smooth transition near rated wind speed.
    P = zeros(size(v));
    cp = 0.45;
    rho = 1.225;
    A = 2.0e3;              % swept area, m^2, for a multi-MW rotor
    for k = 1:numel(v)
        if v(k) < vci || v(k) >= vco
            P(k) = 0;
        elseif v(k) < vr
            P(k) = max(0, 0.5*rho*A*cp*v(k)^3);
            P(k) = min(P(k), Prated);
        else
            P(k) = Prated;
        end
    end
end

function [Vt, I, soc, loss] = battery_rint(P, soc0, QAh, R0, dt)
    N = numel(P);
    Vt = zeros(N,1); I = zeros(N,1); soc = zeros(N,1); loss = zeros(N,1);
    s = soc0;
    for k = 1:N
        Voc = 500 + 100*s;
        Pk = P(k);
        disc = Voc^2 - 4*R0*Pk;
        if disc < 0
            Pk = sign(Pk)*Voc^2/(4*R0);
            disc = 0;
        end
        Ik = (Voc - sqrt(disc))/(2*R0);
        Vtk = Voc - Ik*R0;
        s = s - Ik*dt/(3600*QAh);
        s = min(max(s,0.10),0.95);
        Vt(k) = Vtk; I(k) = Ik; soc(k) = s; loss(k) = Ik^2*R0;
    end
end

function [Vt, I, soc, loss] = sc_rc(P, V0, C, ESR, Vmax, Vmin, dt)
    N = numel(P);
    Vt = zeros(N,1); I = zeros(N,1); soc = zeros(N,1); loss = zeros(N,1);
    Emax = 0.5*C*Vmax^2/3.6e6;
    Emin = 0.5*C*Vmin^2/3.6e6;
    E = 0.5*C*V0^2/3.6e6;
    for k = 1:N
        Vc = sqrt(max(E,0)*2*3.6e6/C);
        Pk = P(k);
        disc = Vc^2 - 4*ESR*Pk;
        if disc < 0
            Pk = sign(Pk)*Vc^2/(4*ESR);
            disc = 0;
        end
        Ik = (Vc - sqrt(disc))/(2*ESR);
        Vtk = Vc - Ik*ESR;
        E = E - Vc*Ik*dt/3.6e6;
        E = min(max(E,Emin),Emax);
        Vt(k) = Vtk; I(k) = Ik; soc(k) = E/Emax; loss(k) = Ik^2*ESR;
    end
end
