"""Weather and vehicle light state derived from the plan's environment block."""

# road_surface -> (wetness, puddles), in percent
SURFACE_WATER = {"dry": (0.0, 0.0), "wet": (70.0, 30.0), "snow": (30.0, 0.0)}


def weather_for(env):
    """Map spec['environment'] ({'time_of_day', 'weather', 'road_surface'}) to CARLA WeatherParameters keyword dict.

    The sun height comes from the time of day, clouds, rain and fog from the weather, and the water on the road from the road
    surface (from the weather when the surface is not known). "unknown" is simulated as a clear day.
    CARLA has no snow: it is shown as an overcast, hazy day without rain."""
    env = env if isinstance(env, dict) else {}
    tod = str(env.get("time_of_day", "day")).lower()
    w = str(env.get("weather", "clear")).lower()
    sun_alt = {"day": 45.0, "dawn": 6.0, "dusk": 8.0, "night": -15.0}.get(tod, 45.0)
    sun_az = {"dawn": 75.0, "dusk": 270.0}.get(tod, 180.0)
    sun_dir = str(env.get("sun_direction", "") or "").strip().lower()
    if tod in ("day", "unknown"):
        if sun_dir == "high_noon":
            sun_alt, sun_az = 62.0, 175.0
        elif sun_dir == "front_low":
            sun_alt, sun_az = 18.0, 180.0
        elif sun_dir == "side":
            sun_alt, sun_az = 34.0, 115.0
        elif sun_dir == "overcast_night" and w == "unknown":
            w = "cloudy"
    presets = {
        "clear":  {"cloudiness": 15.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 0.0, "fog_distance": 100.0, "wetness": 0.0, "wind_intensity": 10.0},
        "cloudy": {"cloudiness": 85.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 5.0, "fog_distance": 75.0, "wetness": 10.0, "wind_intensity": 20.0},
        "rain":   {"cloudiness": 90.0, "precipitation": 60.0, "precipitation_deposits": 40.0, "fog_density": 10.0, "fog_distance": 50.0, "wetness": 70.0, "wind_intensity": 35.0},
        "storm":  {"cloudiness": 98.0, "precipitation": 88.0, "precipitation_deposits": 75.0, "fog_density": 18.0, "fog_distance": 35.0, "wetness": 95.0, "wind_intensity": 65.0},
        "snow":   {"cloudiness": 95.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 20.0, "fog_distance": 40.0, "wetness": 30.0, "wind_intensity": 20.0},
        "fog":    {"cloudiness": 70.0, "precipitation": 0.0, "precipitation_deposits": 0.0, "fog_density": 45.0, "fog_distance": 18.0, "wetness": 15.0, "wind_intensity": 10.0},
    }
    out = dict(presets.get(w, presets["clear"]))
    surface = str(env.get("road_surface", "unknown")).lower()
    if surface in SURFACE_WATER:
        wetness, puddles = SURFACE_WATER[surface]
        if surface == "wet":                                     # heavy rain leaves more water than that
            wetness, puddles = max(wetness, out["wetness"]), max(puddles, out["precipitation_deposits"])
        out["wetness"], out["precipitation_deposits"] = wetness, puddles
    out["sun_altitude_angle"] = sun_alt
    out["sun_azimuth_angle"] = sun_az
    return out


def vehicle_lights_for(env):
    """Return ('low_beam', ...) flags needed for realistic vehicle headlights in low-light / adverse weather."""
    env = env if isinstance(env, dict) else {}
    tod = str(env.get("time_of_day", "day")).lower()
    w = str(env.get("weather", "clear")).lower()
    flags = []
    if tod in ("night", "dusk", "dawn") or w in ("rain", "storm", "snow", "fog"):
        flags.extend(("position", "low_beam"))
    if w in ("fog", "storm"):
        flags.append("fog")
    return tuple(flags)


def _apply_vehicle_lights(actor, env, braking=False, blinker=None):
    """Set CARLA vehicle headlights (low-light/weather) plus dynamic brake lights and left/right turn signals."""
    if actor is None or not getattr(actor, "is_alive", True):
        return
    if not str(getattr(actor, "type_id", "")).startswith("vehicle."):
        return
    flags = vehicle_lights_for(env)
    if not flags and not braking and not blinker:
        return
    try:
        import carla
        vls = carla.VehicleLightState
        mask = vls.NONE
        if "position" in flags:
            mask = mask | vls.Position
        if "low_beam" in flags:
            mask = mask | vls.LowBeam
        if "fog" in flags:
            mask = mask | vls.Fog
        if braking:
            mask = mask | vls.Brake
        if blinker == "left":
            mask = mask | vls.LeftBlinker
        elif blinker == "right":
            mask = mask | vls.RightBlinker
        actor.set_light_state(vls(mask))
    except Exception:
        pass


def compute_dynamic_light_state(actor_spec, speed_ms, prev_speed_ms, dt, t_sim, brake_cmd=0.0, steer_cmd=0.0,
                                crashed=False):
    """Determine `(braking: bool, blinker: 'left'|'right'|None)` for a vehicle at tick `t_sim`."""
    accel = (float(speed_ms) - float(prev_speed_ms)) / max(float(dt), 1e-3) if prev_speed_ms is not None else 0.0
    sig = (actor_spec or {}).get("signals") or {}
    sig_brake = sig.get("brake_at_s") is not None and float(t_sim) >= float(sig["brake_at_s"]) - 0.1
    braking = bool(crashed or brake_cmd > 0.15 or accel < -1.2 or (sig_brake and speed_ms < 18.0))

    blinker = sig.get("turn_signal") if sig.get("turn_signal") in ("left", "right") else None
    if blinker is None and not crashed:
        ic = (actor_spec or {}).get("intercept")
        if isinstance(ic, dict) and float(t_sim) >= float(ic.get("t_event_s", 0.0)) - float(ic.get("lead_s", 1.4)) - 0.6:
            dd = float(ic.get("lane_dst_d", 0.0)) - float(ic.get("lane_src_d", 0.0))
            if abs(dd) > 1.5:
                blinker = "left" if dd > 0.0 else "right"
        elif abs(float(steer_cmd)) > 0.22 and float(speed_ms) > 1.0:
            blinker = "right" if float(steer_cmd) > 0.0 else "left"
    return braking, blinker

