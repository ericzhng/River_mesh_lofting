#pragma once

// Prismatic trapezoidal channel shared by all stations (the toy solver assumes this).
// Plain floats only, so it is safe to include from .cu files.
struct ChannelSection
{
    float bottomWidth = 20.0f; // flat bed width b              [m]
    float bankSlope   = 2.0f;  // horizontal run per 1 m rise m [-]
    float bankHeight  = 4.5f;  // bank crest above bed          [m]
    float manning     = 0.035f;// Manning roughness n           [s/m^(1/3)]
};
