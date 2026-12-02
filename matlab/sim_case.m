function res = sim_case(cfg)
%SIM_CASE Reduced-order energy-flow simulation for one case.
%   cfg contains the time vector, wind and load profiles, the storage
%   parameters, and the batt_only flag.  The function returns the power,
%   state-of-charge, unmet-load and curtailment traces plus the metrics.

    t = cfg.t; wind = cfg.wind; load = cfg.load; N = numel(t); dt = cfg.dt;
    pb = zeros(N,1); psc = zeros(N,1); unmet = zeros(N,1); curt = zeros(N,1);
    socb = zeros(N,1); socsc = zeros(N,1);
    Eb = cfg.Eb0; Esc = cfg.Esc0; pbPrev = 0; pbF = 0;

    for k = 1:N
        pdef = load(k) - wind(k);

        % Battery supervisory reference: low-pass filter plus SoC restoration.
        pbF = pbF + dt/cfg.tau*(pdef - pbF);
        socNow = Eb/cfg.Ebcap;
        ref = pbF + cfg.ksoc*cfg.Pbmax*(socNow - cfg.socref);
        ref = pbPrev + min(max(ref - pbPrev,-cfg.rate*dt), cfg.rate*dt);
        ref = min(max(ref,-cfg.Pbmax),cfg.Pbmax);

        % Smooth taper into the energy limits.
        taperDis = min(1,max(0,(Eb-cfg.Ebmin)/(0.05*cfg.Ebcap)));
        taperChg = min(1,max(0,(cfg.Ebmax-Eb)/(0.05*cfg.Ebcap)));
        maxDis = max(0,(Eb-cfg.Ebmin)*3600*cfg.etad/dt)*taperDis;
        maxChg = max(0,(cfg.Ebmax-Eb)*3600/(cfg.etac*dt))*taperChg;
        pbk = min(max(ref,-maxChg),maxDis);
        pbk = pbPrev + min(max(pbk-pbPrev,-cfg.rate*dt), cfg.rate*dt);

        if cfg.batt_only
            psck = 0;
        else
            psck = min(max(pdef-pbk,-cfg.Pscmax),cfg.Pscmax);
            taperDisS = min(1,max(0,(Esc-cfg.Escmin)/(0.05*cfg.Escmax)));
            taperChgS = min(1,max(0,(cfg.Escmax-Esc)/(0.05*cfg.Escmax)));
            maxDisS = max(0,(Esc-cfg.Escmin)*3600*cfg.etasc/dt)*taperDisS;
            maxChgS = max(0,(cfg.Escmax-Esc)*3600/(cfg.etasc*dt))*taperChgS;
            psck = min(max(psck,-maxChgS),maxDisS);
        end

        pbal = pdef - pbk - psck;
        if pbal > 0
            unmet(k) = pbal;
        else
            curt(k) = -pbal;
        end

        % Energy updates with one-way efficiency.
        if pbk >= 0
            Eb = Eb - pbk*dt/(3600*cfg.etad);
        else
            Eb = Eb - pbk*dt*cfg.etac/3600;
        end
        Eb = min(max(Eb,cfg.Ebmin),cfg.Ebmax);

        if psck >= 0
            Esc = Esc - psck*dt/(3600*cfg.etasc);
        else
            Esc = Esc - psck*dt*cfg.etasc/3600;
        end
        Esc = min(max(Esc,cfg.Escmin),cfg.Escmax);

        pb(k) = pbk; psc(k) = psck; pbPrev = pbk;
        socb(k) = Eb/cfg.Ebcap;
        socsc(k) = Esc/cfg.Escmax;
    end

    res = struct('pb',pb,'psc',psc,'unmet',unmet,'curt',curt, ...
        'socb',socb,'socsc',socsc,'dt',dt,'Ebmax',cfg.Ebmax, ...
        'Ebmin',cfg.Ebmin,'Escmax',cfg.Escmax,'Escmin',cfg.Escmin);
    res.unmetE = sum(max(unmet,0))*dt/3600;
    res.curtE = sum(max(curt,0))*dt/3600;
    res.maxUnmet = max(unmet);
    res.battThru = sum(abs(pb))*dt/3600;
    res.scThru = sum(abs(psc))*dt/3600;
    res.maxRamp = max(abs(diff(pb)))/dt;
    res.minSocB = min(socb); res.maxSocB = max(socb); res.endSocB = socb(end);
    res.minSocS = min(socsc); res.maxSocS = max(socsc);
end
