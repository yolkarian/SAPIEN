#ifndef SAPIEN_COMMON_OPENPBR_GLSL
#define SAPIEN_COMMON_OPENPBR_GLSL

// The first batch of OpenPBR Surface 1.1 (https://academysoftwarefoundation.github.io/OpenPBR/):
// fuzz over coat over a base substrate that mixes metal (F82-tint Fresnel) with a dielectric
// (specular reflection over Lambertian diffuse, or translucent), all GGX microfacet lobes with
// anisotropy on the base. Layers combine by albedo scaling: a layer scales what lies below by
// one minus its directional albedo at the view direction, and the coat also by its absorption
// along both directions. Approximations: the coat albedo is its Fresnel factor at the view
// direction; the dielectric base's albedo is tabulated below, since microfacet shadowing keeps a
// rough lobe's albedo far below its Fresnel factor near grazing; the fuzz lobe is the Charlie
// sheen with the Estevez-Kulla shadowing, whose albedo is tabulated below; the diffuse lobe is
// Lambertian.
//
// Every direction is in the local shading frame (z = shading normal, x = tangent) and points
// away from the surface; wo is the view direction, above the surface (wo.z > 0). "f" functions
// return the BSDF times |cos(wi)|.

#include "./material.glsl"

const float OPENPBR_PI = 3.14159265358979;
// roughness 0.045, the smallest any lobe uses
const float OPENPBR_MIN_ALPHA = 0.002025;

struct OpenPBR {
  vec3 base;              // base_weight * base_color
  float metallic;
  vec3 specularColor;
  float specularWeight;   // metal Fresnel scale (the dielectric one is folded into eta)
  float eta;              // dielectric IOR ratio across the interface, inside over the side of wo
  float baseEta;          // the ratio the base's Fresnel uses: against the coat, never below 1
                          // outside a body (no total internal reflection at the base)
  vec2 alpha;             // GGX alpha along tangent and bitangent of the base
  float transmission;
  vec3 transmissionTint;  // tint of light entering through the interface
  bool thinWalled;
  bool interior;          // wo inside a translucent body: only the bare dielectric interface
  float coatWeight;
  vec3 coatColor;
  float coatAlpha;
  float coatEta;
  float fuzzWeight;
  vec3 fuzzColor;
  float fuzzRoughness;
  // inside a body: the coat and fuzz of the far surface, which the light leaving the body crosses
  // once (clamp(coatWeight) is 0 on interior surfaces, so they are kept separately)
  vec3 exitCoatColor;
  float exitCoatEta;
  float exitCoatWeight;
  float exitFuzzWeight;
  float exitFuzzRoughness;
};

float openpbrLuminance(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

float openpbrPow5(float x) {
  float x2 = x * x;
  return x2 * x2 * x;
}

// unpolarized Fresnel reflectance; eta = n(transmitted side) / n(incident side)
float openpbrFresnel(float cosI, float eta) {
  float c = abs(cosI);
  float g2 = eta * eta - 1.0 + c * c;
  if (g2 <= 0.0) {
    return 1.0; // total internal reflection
  }
  float g = sqrt(g2);
  float a = (g - c) / (g + c);
  float b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0);
  return 0.5 * a * a * (1.0 + b * b);
}

// OpenPBR's specular_weight: scale the normal-incidence reflectance through the IOR ratio
float openpbrModulatedEta(float eta, float weight) {
  float r = (1.0 - eta) / (1.0 + eta);
  float e = sign(eta - 1.0) * sqrt(clamp(weight * r * r, 0.0, 0.9999));
  return (1.0 + e) / (1.0 - e);
}

// keep the ratio of a refraction away from 1, where the half vector wo + eta * wi vanishes
float openpbrRefractionEta(float eta) {
  return abs(eta - 1.0) < 1e-4 ? 1.0001 : eta;
}

// F82-tint metal Fresnel: Schlick from F0 = base, pulled toward `tint` times Schlick near 82 deg.
// The weight is in [0, 1] for metals: above 1 the lobe would reflect more than it receives.
vec3 openpbrMetalFresnel(float mu, vec3 f0, vec3 tint, float weight) {
  const float muBar = 1.0 / 7.0;
  const float barWeight = muBar * 0.39656; // muBar * (1 - muBar)^6
  vec3 schlick = f0 + (1.0 - f0) * openpbrPow5(1.0 - mu);
  vec3 schlickBar = f0 + (1.0 - f0) * openpbrPow5(1.0 - muBar);
  // mu can reach 1 + eps: pow of a negative base is undefined
  float k = mu * pow(max(1.0 - mu, 0.0), 6.0) / barWeight;
  return clamp(weight, 0.0, 1.0) * clamp(schlick - k * (schlickBar - tint * schlickBar), 0.0, 1.0);
}

// ---- anisotropic GGX ----

float openpbrGgxD(vec3 h, vec2 a) {
  if (h.z <= 0.0) {
    return 0.0;
  }
  vec3 s = vec3(h.x / a.x, h.y / a.y, h.z);
  float d = dot(s, s);
  return 1.0 / (OPENPBR_PI * a.x * a.y * d * d);
}

float openpbrGgxLambda(vec3 w, vec2 a) {
  float z2 = max(w.z * w.z, 1e-12);
  float t = (a.x * a.x * w.x * w.x + a.y * a.y * w.y * w.y) / z2;
  return 0.5 * (sqrt(1.0 + t) - 1.0);
}

float openpbrGgxG1(vec3 w, vec2 a) { return 1.0 / (1.0 + openpbrGgxLambda(w, a)); }

float openpbrGgxG2(vec3 wo, vec3 wi, vec2 a) {
  return 1.0 / (1.0 + openpbrGgxLambda(wo, a) + openpbrGgxLambda(wi, a));
}

// a micronormal visible from wo (Heitz 2018), u in [0, 1)^2
vec3 openpbrSampleGgxVisible(vec3 wo, vec2 a, vec2 u) {
  vec3 vh = normalize(vec3(a.x * wo.x, a.y * wo.y, wo.z));
  float lensq = vh.x * vh.x + vh.y * vh.y;
  vec3 t1 = lensq > 0.0 ? vec3(-vh.y, vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
  vec3 t2 = cross(vh, t1);
  float r = sqrt(u.x);
  float phi = 2.0 * OPENPBR_PI * u.y;
  float p1 = r * cos(phi);
  float p2 = r * sin(phi);
  float s = 0.5 * (1.0 + vh.z);
  p2 = (1.0 - s) * sqrt(max(1.0 - p1 * p1, 0.0)) + s * p2;
  vec3 nh = p1 * t1 + p2 * t2 + sqrt(max(1.0 - p1 * p1 - p2 * p2, 0.0)) * vh;
  return normalize(vec3(a.x * nh.x, a.y * nh.y, max(nh.z, 1e-6)));
}

// solid-angle pdf of the reflection of wo about a visible micronormal
float openpbrGgxReflectionPdf(vec3 wo, vec3 h, vec2 a) {
  return openpbrGgxG1(wo, a) * openpbrGgxD(h, a) / (4.0 * wo.z);
}

// D * G2 / (4 cos(wo)): a microfacet reflection lobe times cos(wi), without its Fresnel factor
float openpbrGgxReflection(vec3 wo, vec3 wi, vec3 h, vec2 a) {
  return openpbrGgxD(h, a) * openpbrGgxG2(wo, wi, a) / (4.0 * wo.z);
}

vec2 openpbrAlpha(float roughness, float anisotropy) {
  float a = roughness * roughness;
  float at = a * sqrt(2.0 / (1.0 + (1.0 - anisotropy) * (1.0 - anisotropy)));
  return max(vec2(at, (1.0 - anisotropy) * at), vec2(OPENPBR_MIN_ALPHA));
}

// ---- albedo of the dielectric reflection ----

// The share of light the dielectric base's GGX reflection (D * G2 / (4 cos(wo)) times the exact
// Fresnel factor) reflects toward cos(wo) = mu, over that Fresnel factor at mu:
// E(mu, alpha, eta) / F(mu, eta), [sqrt(r)][roughness][sqrt(mu)] at the nodes of uniform
// 10 x 16 x 12 grids over [0, 1]^3, r = (eta - 1) / (eta + 1). Each node integrates 65536
// visible-normal samples; trilinear interpolation stays within 0.01 of the albedo at random
// test points with r > 0.005 (specular_weight above 0.001 at ior 1.5).
const float OPENPBR_DIELECTRIC_ALBEDO_RATIO[1920] = float[1920](
  0.7553, 0.9173, 0.9902, 1.0011, 1.0018, 1.0012, 1.0007, 1.0005, 1.0003, 1.0002, 1.0001, 1.0000,
  0.6269, 0.7578, 0.9561, 0.9995, 1.0083, 1.0057, 1.0035, 1.0022, 1.0015, 1.0010, 1.0004, 1.0000,
  0.3057, 0.3718, 0.6202, 0.9003, 1.0198, 1.0406, 1.0353, 1.0325, 1.0250, 1.0158, 1.0061, 1.0001,
  0.1440, 0.1759, 0.3117, 0.6016, 0.9012, 1.0459, 1.0829, 1.0831, 1.0741, 1.0532, 1.0234, 1.0029,
  0.0707, 0.0863, 0.1570, 0.3427, 0.6449, 0.9162, 1.0655, 1.1248, 1.1388, 1.1172, 1.0540, 1.0006,
  0.0370, 0.0451, 0.0832, 0.1931, 0.4131, 0.6930, 0.9334, 1.0905, 1.1731, 1.1807, 1.0920, 0.9958,
  0.0207, 0.0254, 0.0469, 0.1126, 0.2588, 0.4837, 0.7367, 0.9638, 1.1342, 1.2085, 1.1214, 0.9849,
  0.0124, 0.0153, 0.0281, 0.0687, 0.1646, 0.3291, 0.5469, 0.7884, 1.0201, 1.1758, 1.1262, 0.9640,
  0.0079, 0.0097, 0.0178, 0.0438, 0.1076, 0.2245, 0.3959, 0.6144, 0.8649, 1.0838, 1.0931, 0.9268,
  0.0053, 0.0065, 0.0118, 0.0291, 0.0725, 0.1554, 0.2854, 0.4677, 0.7051, 0.9548, 1.0221, 0.8695,
  0.0037, 0.0046, 0.0081, 0.0201, 0.0503, 0.1096, 0.2072, 0.3535, 0.5627, 0.8143, 0.9230, 0.7931,
  0.0027, 0.0034, 0.0059, 0.0143, 0.0358, 0.0789, 0.1521, 0.2677, 0.4450, 0.6800, 0.8094, 0.7023,
  0.0021, 0.0026, 0.0045, 0.0104, 0.0261, 0.0579, 0.1133, 0.2041, 0.3512, 0.5607, 0.6933, 0.6049,
  0.0017, 0.0020, 0.0035, 0.0079, 0.0195, 0.0433, 0.0856, 0.1570, 0.2778, 0.4588, 0.5830, 0.5085,
  0.0014, 0.0016, 0.0028, 0.0061, 0.0148, 0.0329, 0.0655, 0.1220, 0.2206, 0.3736, 0.4834, 0.4192,
  0.0012, 0.0013, 0.0022, 0.0047, 0.0115, 0.0254, 0.0508, 0.0957, 0.1760, 0.3034, 0.3965, 0.3407,
  0.8476, 0.9408, 0.9917, 0.9982, 0.9998, 1.0003, 1.0004, 1.0003, 1.0003, 1.0002, 1.0001, 1.0000,
  0.7759, 0.8267, 0.9647, 0.9905, 0.9992, 1.0015, 1.0019, 1.0016, 1.0013, 1.0009, 1.0003, 1.0000,
  0.5181, 0.5540, 0.7090, 0.8780, 0.9644, 1.0022, 1.0158, 1.0218, 1.0202, 1.0139, 1.0056, 1.0001,
  0.3247, 0.3520, 0.4490, 0.6273, 0.8207, 0.9553, 1.0244, 1.0518, 1.0582, 1.0462, 1.0212, 1.0027,
  0.2011, 0.2183, 0.2799, 0.4046, 0.5988, 0.8108, 0.9723, 1.0648, 1.1050, 1.1001, 1.0484, 1.0003,
  0.1261, 0.1367, 0.1755, 0.2579, 0.4051, 0.6145, 0.8355, 1.0115, 1.1212, 1.1512, 1.0815, 0.9952,
  0.0811, 0.0878, 0.1124, 0.1667, 0.2702, 0.4387, 0.6585, 0.8852, 1.0728, 1.1687, 1.1056, 0.9839,
  0.0538, 0.0582, 0.0742, 0.1104, 0.1822, 0.3079, 0.4940, 0.7237, 0.9608, 1.1314, 1.1059, 0.9624,
  0.0370, 0.0400, 0.0506, 0.0753, 0.1253, 0.2170, 0.3636, 0.5676, 0.8154, 1.0412, 1.0705, 0.9246,
  0.0264, 0.0285, 0.0357, 0.0529, 0.0883, 0.1550, 0.2673, 0.4367, 0.6681, 0.9185, 0.9996, 0.8668,
  0.0196, 0.0210, 0.0260, 0.0383, 0.0637, 0.1127, 0.1980, 0.3343, 0.5373, 0.7860, 0.9026, 0.7901,
  0.0151, 0.0160, 0.0196, 0.0285, 0.0471, 0.0835, 0.1484, 0.2567, 0.4287, 0.6595, 0.7920, 0.6992,
  0.0120, 0.0127, 0.0152, 0.0216, 0.0356, 0.0629, 0.1127, 0.1985, 0.3417, 0.5467, 0.6792, 0.6019,
  0.0099, 0.0103, 0.0122, 0.0170, 0.0274, 0.0483, 0.0868, 0.1549, 0.2729, 0.4498, 0.5721, 0.5057,
  0.0084, 0.0086, 0.0099, 0.0135, 0.0216, 0.0377, 0.0677, 0.1220, 0.2187, 0.3682, 0.4751, 0.4168,
  0.0073, 0.0074, 0.0083, 0.0110, 0.0172, 0.0298, 0.0535, 0.0970, 0.1760, 0.3005, 0.3902, 0.3386,
  0.8886, 0.9510, 0.9940, 0.9984, 0.9994, 0.9998, 1.0000, 1.0001, 1.0002, 1.0001, 1.0001, 1.0000,
  0.8492, 0.8586, 0.9734, 0.9916, 0.9973, 0.9993, 1.0002, 1.0006, 1.0007, 1.0006, 1.0003, 1.0000,
  0.6590, 0.6688, 0.7734, 0.8984, 0.9569, 0.9842, 0.9986, 1.0078, 1.0113, 1.0094, 1.0042, 1.0001,
  0.4822, 0.4999, 0.5655, 0.6932, 0.8261, 0.9189, 0.9766, 1.0113, 1.0296, 1.0299, 1.0153, 1.0021,
  0.3457, 0.3602, 0.4089, 0.5011, 0.6359, 0.7802, 0.9019, 0.9905, 1.0456, 1.0615, 1.0335, 0.9993,
  0.2470, 0.2574, 0.2927, 0.3588, 0.4649, 0.6089, 0.7695, 0.9185, 1.0331, 1.0863, 1.0538, 0.9934,
  0.1778, 0.1851, 0.2100, 0.2576, 0.3366, 0.4560, 0.6153, 0.7979, 0.9720, 1.0827, 1.0642, 0.9808,
  0.1299, 0.1351, 0.1526, 0.1869, 0.2452, 0.3381, 0.4754, 0.6582, 0.8673, 1.0372, 1.0534, 0.9576,
  0.0970, 0.1006, 0.1129, 0.1378, 0.1809, 0.2519, 0.3634, 0.5271, 0.7420, 0.9528, 1.0124, 0.9179,
  0.0742, 0.0766, 0.0854, 0.1036, 0.1357, 0.1899, 0.2784, 0.4173, 0.6184, 0.8454, 0.9423, 0.8586,
  0.0582, 0.0599, 0.0661, 0.0796, 0.1037, 0.1452, 0.2152, 0.3301, 0.5087, 0.7316, 0.8507, 0.7809,
  0.0470, 0.0481, 0.0525, 0.0625, 0.0808, 0.1129, 0.1683, 0.2625, 0.4165, 0.6227, 0.7482, 0.6898,
  0.0390, 0.0396, 0.0427, 0.0500, 0.0641, 0.0892, 0.1333, 0.2103, 0.3409, 0.5242, 0.6440, 0.5927,
  0.0332, 0.0334, 0.0355, 0.0410, 0.0518, 0.0716, 0.1069, 0.1699, 0.2795, 0.4379, 0.5447, 0.4973,
  0.0290, 0.0288, 0.0301, 0.0341, 0.0426, 0.0583, 0.0867, 0.1383, 0.2296, 0.3637, 0.4542, 0.4094,
  0.0258, 0.0254, 0.0260, 0.0289, 0.0355, 0.0480, 0.0711, 0.1133, 0.1890, 0.3006, 0.3746, 0.3323,
  0.9034, 0.9546, 0.9949, 0.9987, 0.9994, 0.9998, 0.9999, 1.0000, 1.0001, 1.0001, 1.0000, 1.0000,
  0.8771, 0.8702, 0.9770, 0.9928, 0.9974, 0.9989, 0.9997, 1.0002, 1.0004, 1.0004, 1.0002, 1.0000,
  0.7211, 0.7180, 0.8013, 0.9113, 0.9605, 0.9822, 0.9938, 1.0017, 1.0056, 1.0055, 1.0027, 1.0001,
  0.5627, 0.5742, 0.6230, 0.7310, 0.8434, 0.9187, 0.9650, 0.9943, 1.0119, 1.0163, 1.0092, 1.0014,
  0.4307, 0.4426, 0.4826, 0.5599, 0.6735, 0.7917, 0.8893, 0.9620, 1.0108, 1.0306, 1.0187, 0.9981,
  0.3281, 0.3376, 0.3694, 0.4273, 0.5179, 0.6371, 0.7668, 0.8878, 0.9845, 1.0360, 1.0267, 0.9912,
  0.2511, 0.2583, 0.2824, 0.3266, 0.3964, 0.4975, 0.6284, 0.7773, 0.9214, 1.0183, 1.0243, 0.9770,
  0.1944, 0.1997, 0.2177, 0.2513, 0.3052, 0.3867, 0.5027, 0.6545, 0.8274, 0.9695, 1.0034, 0.9516,
  0.1530, 0.1569, 0.1702, 0.1958, 0.2377, 0.3027, 0.4003, 0.5402, 0.7201, 0.8930, 0.9577, 0.9097,
  0.1230, 0.1257, 0.1355, 0.1551, 0.1878, 0.2397, 0.3206, 0.4435, 0.6154, 0.8003, 0.8887, 0.8486,
  0.1010, 0.1028, 0.1100, 0.1251, 0.1508, 0.1925, 0.2594, 0.3651, 0.5215, 0.7029, 0.8027, 0.7697,
  0.0850, 0.0861, 0.0912, 0.1028, 0.1231, 0.1569, 0.2123, 0.3023, 0.4406, 0.6088, 0.7080, 0.6782,
  0.0731, 0.0736, 0.0772, 0.0860, 0.1022, 0.1297, 0.1756, 0.2519, 0.3720, 0.5218, 0.6120, 0.5816,
  0.0643, 0.0643, 0.0666, 0.0733, 0.0862, 0.1087, 0.1468, 0.2112, 0.3140, 0.4434, 0.5201, 0.4871,
  0.0577, 0.0572, 0.0585, 0.0635, 0.0737, 0.0921, 0.1239, 0.1780, 0.2648, 0.3740, 0.4359, 0.4005,
  0.0527, 0.0518, 0.0521, 0.0557, 0.0638, 0.0789, 0.1053, 0.1505, 0.2232, 0.3134, 0.3611, 0.3247,
  0.9098, 0.9562, 0.9954, 0.9988, 0.9995, 0.9998, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.8895, 0.8753, 0.9787, 0.9936, 0.9977, 0.9990, 0.9996, 1.0000, 1.0002, 1.0002, 1.0001, 1.0000,
  0.7517, 0.7420, 0.8152, 0.9189, 0.9641, 0.9833, 0.9931, 0.9995, 1.0026, 1.0028, 1.0015, 1.0000,
  0.6066, 0.6146, 0.6547, 0.7538, 0.8576, 0.9252, 0.9649, 0.9891, 1.0032, 1.0074, 1.0045, 1.0008,
  0.4821, 0.4926, 0.5278, 0.5983, 0.7031, 0.8102, 0.8953, 0.9560, 0.9948, 1.0111, 1.0074, 0.9970,
  0.3825, 0.3916, 0.4219, 0.4766, 0.5613, 0.6707, 0.7857, 0.8881, 0.9652, 1.0055, 1.0065, 0.9891,
  0.3055, 0.3129, 0.3374, 0.3814, 0.4491, 0.5443, 0.6630, 0.7914, 0.9072, 0.9809, 0.9950, 0.9734,
  0.2472, 0.2529, 0.2724, 0.3078, 0.3629, 0.4427, 0.5513, 0.6855, 0.8264, 0.9330, 0.9670, 0.9460,
  0.2035, 0.2078, 0.2231, 0.2517, 0.2969, 0.3638, 0.4592, 0.5868, 0.7359, 0.8646, 0.9184, 0.9021,
  0.1708, 0.1741, 0.1860, 0.2092, 0.2465, 0.3030, 0.3858, 0.5020, 0.6472, 0.7840, 0.8507, 0.8393,
  0.1465, 0.1488, 0.1580, 0.1769, 0.2079, 0.2557, 0.3275, 0.4312, 0.5659, 0.6992, 0.7691, 0.7593,
  0.1283, 0.1298, 0.1368, 0.1521, 0.1780, 0.2186, 0.2808, 0.3721, 0.4933, 0.6157, 0.6803, 0.6675,
  0.1146, 0.1154, 0.1207, 0.1329, 0.1545, 0.1891, 0.2427, 0.3223, 0.4288, 0.5364, 0.5903, 0.5713,
  0.1043, 0.1044, 0.1081, 0.1179, 0.1358, 0.1652, 0.2111, 0.2798, 0.3716, 0.4627, 0.5038, 0.4777,
  0.0964, 0.0959, 0.0982, 0.1059, 0.1207, 0.1455, 0.1846, 0.2431, 0.3207, 0.3954, 0.4239, 0.3922,
  0.0904, 0.0893, 0.0903, 0.0961, 0.1082, 0.1290, 0.1620, 0.2113, 0.2756, 0.3351, 0.3525, 0.3177,
  0.9114, 0.9565, 0.9956, 0.9989, 0.9996, 0.9998, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.8931, 0.8768, 0.9794, 0.9940, 0.9980, 0.9992, 0.9997, 1.0000, 1.0001, 1.0001, 1.0000, 1.0000,
  0.7635, 0.7515, 0.8216, 0.9238, 0.9677, 0.9856, 0.9941, 0.9990, 1.0011, 1.0013, 1.0007, 1.0000,
  0.6276, 0.6346, 0.6721, 0.7691, 0.8706, 0.9348, 0.9702, 0.9896, 0.9994, 1.0022, 1.0013, 1.0003,
  0.5119, 0.5223, 0.5572, 0.6272, 0.7307, 0.8337, 0.9111, 0.9611, 0.9890, 1.0000, 0.9999, 0.9962,
  0.4196, 0.4294, 0.4615, 0.5183, 0.6044, 0.7119, 0.8185, 0.9047, 0.9615, 0.9887, 0.9932, 0.9874,
  0.3483, 0.3567, 0.3847, 0.4334, 0.5058, 0.6027, 0.7156, 0.8257, 0.9122, 0.9617, 0.9760, 0.9705,
  0.2941, 0.3012, 0.3250, 0.3672, 0.4298, 0.5153, 0.6222, 0.7397, 0.8457, 0.9165, 0.9437, 0.9416,
  0.2534, 0.2592, 0.2793, 0.3159, 0.3709, 0.4468, 0.5447, 0.6590, 0.7715, 0.8552, 0.8935, 0.8961,
  0.2228, 0.2275, 0.2445, 0.2763, 0.3248, 0.3926, 0.4814, 0.5880, 0.6975, 0.7838, 0.8269, 0.8319,
  0.1999, 0.2035, 0.2178, 0.2454, 0.2882, 0.3488, 0.4289, 0.5261, 0.6273, 0.7081, 0.7484, 0.7512,
  0.1827, 0.1854, 0.1972, 0.2211, 0.2588, 0.3127, 0.3844, 0.4714, 0.5615, 0.6319, 0.6635, 0.6591,
  0.1696, 0.1714, 0.1812, 0.2016, 0.2346, 0.2822, 0.3456, 0.4221, 0.4998, 0.5574, 0.5774, 0.5632,
  0.1597, 0.1607, 0.1684, 0.1858, 0.2144, 0.2559, 0.3111, 0.3770, 0.4421, 0.4863, 0.4944, 0.4704,
  0.1521, 0.1522, 0.1581, 0.1726, 0.1971, 0.2329, 0.2802, 0.3357, 0.3882, 0.4197, 0.4172, 0.3858,
  0.1462, 0.1455, 0.1496, 0.1614, 0.1821, 0.2125, 0.2522, 0.2977, 0.3385, 0.3586, 0.3478, 0.3123,
  0.9086, 0.9559, 0.9955, 0.9990, 0.9996, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.8886, 0.8750, 0.9793, 0.9944, 0.9984, 0.9994, 0.9998, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.7590, 0.7488, 0.8227, 0.9278, 0.9724, 0.9893, 0.9962, 0.9994, 1.0003, 1.0004, 1.0002, 1.0000,
  0.6306, 0.6392, 0.6810, 0.7831, 0.8871, 0.9492, 0.9793, 0.9926, 0.9979, 0.9993, 0.9994, 1.0000,
  0.5265, 0.5391, 0.5799, 0.6573, 0.7662, 0.8676, 0.9352, 0.9714, 0.9878, 0.9940, 0.9955, 0.9956,
  0.4470, 0.4595, 0.4997, 0.5673, 0.6625, 0.7712, 0.8657, 0.9295, 0.9643, 0.9800, 0.9854, 0.9863,
  0.3880, 0.3996, 0.4375, 0.5003, 0.5861, 0.6880, 0.7894, 0.8710, 0.9241, 0.9525, 0.9648, 0.9685,
  0.3446, 0.3552, 0.3902, 0.4492, 0.5291, 0.6237, 0.7214, 0.8074, 0.8707, 0.9099, 0.9302, 0.9386,
  0.3128, 0.3223, 0.3545, 0.4097, 0.4850, 0.5736, 0.6649, 0.7469, 0.8108, 0.8539, 0.8792, 0.8920,
  0.2895, 0.2978, 0.3272, 0.3787, 0.4493, 0.5324, 0.6169, 0.6916, 0.7494, 0.7890, 0.8134, 0.8269,
  0.2723, 0.2795, 0.3062, 0.3537, 0.4195, 0.4966, 0.5740, 0.6402, 0.6886, 0.7194, 0.7367, 0.7456,
  0.2596, 0.2657, 0.2897, 0.3332, 0.3937, 0.4643, 0.5339, 0.5907, 0.6285, 0.6478, 0.6542, 0.6535,
  0.2500, 0.2550, 0.2764, 0.3158, 0.3707, 0.4342, 0.4952, 0.5422, 0.5689, 0.5764, 0.5704, 0.5578,
  0.2428, 0.2467, 0.2654, 0.3006, 0.3497, 0.4057, 0.4576, 0.4943, 0.5102, 0.5065, 0.4894, 0.4655,
  0.2373, 0.2400, 0.2561, 0.2871, 0.3303, 0.3785, 0.4210, 0.4475, 0.4532, 0.4399, 0.4138, 0.3815,
  0.2330, 0.2346, 0.2479, 0.2748, 0.3121, 0.3524, 0.3856, 0.4024, 0.3989, 0.3778, 0.3456, 0.3086,
  0.8988, 0.9537, 0.9953, 0.9992, 0.9998, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.8719, 0.8685, 0.9787, 0.9951, 0.9992, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.7342, 0.7321, 0.8209, 0.9353, 0.9810, 0.9950, 0.9987, 0.9998, 0.9999, 0.9999, 0.9999, 1.0000,
  0.6159, 0.6314, 0.6900, 0.8084, 0.9171, 0.9712, 0.9900, 0.9955, 0.9972, 0.9978, 0.9984, 0.9998,
  0.5321, 0.5521, 0.6131, 0.7125, 0.8304, 0.9194, 0.9637, 0.9810, 0.9877, 0.9910, 0.9932, 0.9953,
  0.4761, 0.4971, 0.5618, 0.6581, 0.7675, 0.8617, 0.9215, 0.9521, 0.9672, 0.9757, 0.9815, 0.9857,
  0.4396, 0.4607, 0.5269, 0.6252, 0.7311, 0.8187, 0.8770, 0.9119, 0.9334, 0.9482, 0.9592, 0.9675,
  0.4160, 0.4368, 0.5031, 0.6030, 0.7087, 0.7902, 0.8394, 0.8683, 0.8891, 0.9073, 0.9234, 0.9369,
  0.4008, 0.4209, 0.4862, 0.5860, 0.6914, 0.7685, 0.8082, 0.8260, 0.8391, 0.8544, 0.8720, 0.8897,
  0.3908, 0.4100, 0.4736, 0.5717, 0.6750, 0.7478, 0.7789, 0.7850, 0.7864, 0.7932, 0.8067, 0.8242,
  0.3842, 0.4023, 0.4635, 0.5584, 0.6577, 0.7249, 0.7479, 0.7430, 0.7321, 0.7270, 0.7310, 0.7427,
  0.3797, 0.3966, 0.4550, 0.5454, 0.6387, 0.6989, 0.7133, 0.6984, 0.6757, 0.6580, 0.6497, 0.6504,
  0.3767, 0.3922, 0.4472, 0.5322, 0.6182, 0.6697, 0.6751, 0.6507, 0.6175, 0.5881, 0.5671, 0.5549,
  0.3745, 0.3886, 0.4399, 0.5187, 0.5962, 0.6379, 0.6338, 0.6004, 0.5581, 0.5190, 0.4870, 0.4628,
  0.3730, 0.3854, 0.4327, 0.5048, 0.5730, 0.6044, 0.5906, 0.5488, 0.4989, 0.4522, 0.4122, 0.3792,
  0.3718, 0.3825, 0.4255, 0.4906, 0.5492, 0.5699, 0.5466, 0.4972, 0.4414, 0.3895, 0.3446, 0.3067,
  0.8691, 0.9477, 0.9955, 0.9998, 1.0001, 1.0001, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.8241, 0.8515, 0.9798, 0.9981, 1.0005, 1.0003, 1.0001, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  0.6736, 0.6987, 0.8343, 0.9636, 0.9969, 1.0001, 0.9996, 0.9996, 0.9997, 0.9998, 0.9999, 1.0000,
  0.5876, 0.6310, 0.7509, 0.8962, 0.9744, 0.9927, 0.9951, 0.9958, 0.9966, 0.9974, 0.9982, 0.9998,
  0.5518, 0.6042, 0.7437, 0.8818, 0.9520, 0.9731, 0.9794, 0.9834, 0.9869, 0.9900, 0.9926, 0.9952,
  0.5430, 0.6009, 0.7609, 0.9102, 0.9595, 0.9573, 0.9549, 0.9597, 0.9671, 0.9743, 0.9804, 0.9855,
  0.5466, 0.6084, 0.7832, 0.9480, 0.9871, 0.9560, 0.9313, 0.9274, 0.9353, 0.9467, 0.9577, 0.9672,
  0.5549, 0.6193, 0.8035, 0.9801, 1.0157, 0.9631, 0.9135, 0.8928, 0.8940, 0.9062, 0.9216, 0.9365,
  0.5642, 0.6299, 0.8194, 1.0022, 1.0357, 0.9686, 0.8984, 0.8587, 0.8473, 0.8542, 0.8702, 0.8892,
  0.5729, 0.6388, 0.8303, 1.0144, 1.0440, 0.9663, 0.8807, 0.8240, 0.7977, 0.7940, 0.8049, 0.8235,
  0.5804, 0.6459, 0.8366, 1.0178, 1.0411, 0.9542, 0.8568, 0.7863, 0.7456, 0.7288, 0.7295, 0.7419,
  0.5865, 0.6510, 0.8388, 1.0139, 1.0285, 0.9325, 0.8255, 0.7439, 0.6907, 0.6606, 0.6484, 0.6496,
  0.5915, 0.6544, 0.8378, 1.0039, 1.0080, 0.9027, 0.7871, 0.6966, 0.6330, 0.5912, 0.5662, 0.5541,
  0.5954, 0.6564, 0.8339, 0.9893, 0.9815, 0.8666, 0.7433, 0.6452, 0.5735, 0.5223, 0.4864, 0.4621,
  0.5984, 0.6572, 0.8278, 0.9711, 0.9504, 0.8260, 0.6957, 0.5916, 0.5136, 0.4555, 0.4118, 0.3786,
  0.6007, 0.6570, 0.8199, 0.9500, 0.9161, 0.7824, 0.6461, 0.5373, 0.4550, 0.3926, 0.3444, 0.3061,
  1.1001, 0.9665, 0.9980, 0.9998, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  1.1488, 0.9112, 0.9893, 0.9980, 0.9997, 0.9999, 0.9999, 1.0000, 1.0000, 1.0000, 1.0000, 1.0000,
  1.1849, 0.9302, 0.9093, 0.9672, 0.9893, 0.9958, 0.9981, 0.9993, 0.9998, 0.9999, 1.0000, 1.0000,
  1.1920, 0.9691, 0.8966, 0.9079, 0.9511, 0.9772, 0.9889, 0.9941, 0.9967, 0.9978, 0.9985, 0.9998,
  1.1945, 0.9856, 0.9210, 0.8879, 0.9045, 0.9382, 0.9638, 0.9785, 0.9865, 0.9909, 0.9934, 0.9953,
  1.1956, 0.9925, 0.9400, 0.8955, 0.8811, 0.8977, 0.9253, 0.9491, 0.9653, 0.9755, 0.9817, 0.9858,
  1.1960, 0.9956, 0.9502, 0.9060, 0.8758, 0.8704, 0.8856, 0.9090, 0.9309, 0.9478, 0.9596, 0.9676,
  1.1962, 0.9966, 0.9539, 0.9114, 0.8746, 0.8537, 0.8524, 0.8659, 0.8862, 0.9066, 0.9239, 0.9371,
  1.1962, 0.9958, 0.9531, 0.9106, 0.8703, 0.8398, 0.8243, 0.8242, 0.8358, 0.8535, 0.8725, 0.8900,
  1.1960, 0.9940, 0.9490, 0.9044, 0.8607, 0.8233, 0.7968, 0.7836, 0.7830, 0.7920, 0.8071, 0.8245,
  1.1958, 0.9916, 0.9426, 0.8939, 0.8456, 0.8020, 0.7666, 0.7419, 0.7285, 0.7256, 0.7313, 0.7430,
  1.1954, 0.9885, 0.9343, 0.8799, 0.8257, 0.7756, 0.7322, 0.6974, 0.6722, 0.6566, 0.6499, 0.6507,
  1.1950, 0.9848, 0.9245, 0.8632, 0.8021, 0.7447, 0.6934, 0.6497, 0.6141, 0.5867, 0.5673, 0.5552,
  1.1945, 0.9808, 0.9135, 0.8444, 0.7754, 0.7103, 0.6513, 0.5994, 0.5548, 0.5175, 0.4871, 0.4631,
  1.1940, 0.9764, 0.9015, 0.8239, 0.7466, 0.6736, 0.6071, 0.5478, 0.4959, 0.4509, 0.4123, 0.3794,
  1.1934, 0.9718, 0.8888, 0.8023, 0.7164, 0.6356, 0.5619, 0.4963, 0.4386, 0.3883, 0.3446, 0.3069
);

// The directional albedo of the dielectric reflection lobe of GGX `alpha` (isotropic equivalent)
// and IOR ratio `eta` toward cosine mu. Rough microfacets shadow most of the Fresnel reflection
// near grazing: there the albedo stays far below F(mu, eta), and the layer below receives the
// rest.
float openpbrDielectricAlbedo(float mu, vec2 alpha, float eta) {
  float f = openpbrFresnel(mu, eta);
  vec3 p = vec3(sqrt(clamp(mu, 0.0, 1.0)), clamp(sqrt(sqrt(alpha.x * alpha.y)), 0.0, 1.0),
                sqrt(clamp(abs(eta - 1.0) / (eta + 1.0), 0.0, 1.0))) *
           vec3(11.0, 15.0, 9.0);
  ivec3 i = min(ivec3(p), ivec3(10, 14, 8));
  vec3 t = p - vec3(i);
  int base = (i.z * 16 + i.y) * 12 + i.x;
  float r[8];
  for (int c = 0; c < 8; ++c) {
    r[c] = OPENPBR_DIELECTRIC_ALBEDO_RATIO[base + (c >> 2) * 192 + ((c >> 1) & 1) * 12 + (c & 1)];
  }
  float ratio = mix(mix(mix(r[0], r[1], t.x), mix(r[2], r[3], t.x), t.y),
                    mix(mix(r[4], r[5], t.x), mix(r[6], r[7], t.x), t.y), t.z);
  return clamp(f * ratio, 0.0, 1.0);
}

// ---- fuzz: Charlie sheen with the Estevez-Kulla shadowing ----

// directional albedo, [roughness][cos(wo)] at cell centres of a 16 x 16 grid over [0, 1]^2
const float OPENPBR_FUZZ_ALBEDO[256] = float[256](
  0.8318, 0.5651, 0.4053, 0.2961, 0.2170, 0.1583, 0.1143, 0.0812, 0.0565, 0.0384, 0.0253, 0.0159, 0.0094, 0.0050, 0.0023, 0.0007,
  0.7861, 0.5572, 0.4160, 0.3165, 0.2422, 0.1849, 0.1402, 0.1050, 0.0775, 0.0563, 0.0399, 0.0273, 0.0178, 0.0108, 0.0057, 0.0023,
  0.7380, 0.5562, 0.4396, 0.3544, 0.2879, 0.2341, 0.1897, 0.1527, 0.1218, 0.0964, 0.0754, 0.0577, 0.0429, 0.0304, 0.0201, 0.0116,
  0.7319, 0.5694, 0.4636, 0.3849, 0.3223, 0.2706, 0.2267, 0.1891, 0.1568, 0.1295, 0.1061, 0.0858, 0.0678, 0.0520, 0.0379, 0.0255,
  0.7422, 0.5889, 0.4881, 0.4127, 0.3521, 0.3013, 0.2576, 0.2196, 0.1863, 0.1579, 0.1331, 0.1110, 0.0912, 0.0731, 0.0566, 0.0415,
  0.7602, 0.6109, 0.5125, 0.4386, 0.3788, 0.3283, 0.2846, 0.2461, 0.2121, 0.1828, 0.1570, 0.1338, 0.1126, 0.0931, 0.0749, 0.0580,
  0.7815, 0.6335, 0.5360, 0.4626, 0.4030, 0.3525, 0.3085, 0.2695, 0.2348, 0.2048, 0.1783, 0.1543, 0.1322, 0.1116, 0.0923, 0.0741,
  0.8037, 0.6554, 0.5579, 0.4845, 0.4248, 0.3740, 0.3296, 0.2902, 0.2549, 0.2243, 0.1972, 0.1726, 0.1498, 0.1285, 0.1084, 0.0894,
  0.8251, 0.6758, 0.5778, 0.5041, 0.4441, 0.3930, 0.3483, 0.3083, 0.2726, 0.2416, 0.2140, 0.1889, 0.1656, 0.1438, 0.1232, 0.1037,
  0.8446, 0.6939, 0.5953, 0.5213, 0.4610, 0.4096, 0.3645, 0.3242, 0.2881, 0.2567, 0.2288, 0.2034, 0.1797, 0.1576, 0.1366, 0.1167,
  0.8613, 0.7093, 0.6102, 0.5358, 0.4753, 0.4236, 0.3783, 0.3378, 0.3014, 0.2698, 0.2417, 0.2160, 0.1922, 0.1698, 0.1486, 0.1286,
  0.8746, 0.7216, 0.6221, 0.5476, 0.4869, 0.4352, 0.3898, 0.3491, 0.3127, 0.2810, 0.2527, 0.2270, 0.2031, 0.1806, 0.1594, 0.1392,
  0.8838, 0.7305, 0.6310, 0.5565, 0.4960, 0.4444, 0.3990, 0.3584, 0.3219, 0.2902, 0.2621, 0.2363, 0.2124, 0.1900, 0.1688, 0.1487,
  0.8888, 0.7356, 0.6366, 0.5625, 0.5024, 0.4510, 0.4059, 0.3655, 0.3292, 0.2977, 0.2697, 0.2441, 0.2204, 0.1981, 0.1770, 0.1570,
  0.8890, 0.7370, 0.6389, 0.5656, 0.5060, 0.4552, 0.4106, 0.3706, 0.3347, 0.3035, 0.2757, 0.2504, 0.2269, 0.2048, 0.1840, 0.1642,
  0.8844, 0.7345, 0.6378, 0.5656, 0.5070, 0.4570, 0.4130, 0.3736, 0.3382, 0.3075, 0.2802, 0.2552, 0.2321, 0.2104, 0.1898, 0.1703
);

float openpbrFuzzAlbedo(float mu, float roughness) {
  // The table holds cell centres in [1/32, 31/32]. Below the first centre the real albedo keeps
  // rising toward grazing; clamping to the first column would under-attenuate the layers above by
  // up to 15% there, so the first column is continued linearly from the two lowest centres.
  float muClamped = max(mu, 1.0 / 32.0);
  vec2 p = clamp(vec2(muClamped, roughness) * 16.0 - 0.5, vec2(0.0), vec2(15.0));
  ivec2 i = min(ivec2(p), ivec2(14));
  vec2 t = p - vec2(i);
  float a = mix(OPENPBR_FUZZ_ALBEDO[i.y * 16 + i.x], OPENPBR_FUZZ_ALBEDO[i.y * 16 + i.x + 1], t.x);
  float b = mix(OPENPBR_FUZZ_ALBEDO[(i.y + 1) * 16 + i.x],
                OPENPBR_FUZZ_ALBEDO[(i.y + 1) * 16 + i.x + 1], t.x);
  float albedo = mix(a, b, t.y);
  if (mu < 1.0 / 32.0) {
    // the value at 3/32 continues the same row: the next column at mu = 1/32
    int row = i.y;
    float next = mix(OPENPBR_FUZZ_ALBEDO[row * 16 + 1], OPENPBR_FUZZ_ALBEDO[(row + 1) * 16 + 1],
                     t.y);
    // centres are 1/16 apart: one table column spans that interval, not 1/32
    albedo += (albedo - next) * (1.0 / 32.0 - mu) * 16.0;
  }
  return clamp(albedo, 0.0, 1.0);
}

float openpbrFuzzLambda(float c, float r) {
  float t = (1.0 - r) * (1.0 - r);
  float a = mix(21.5473, 25.3245, t);
  float b = mix(3.82987, 3.32435, t);
  float cc = mix(0.19823, 0.16801, t);
  float d = mix(-1.97760, -1.27393, t);
  float e = mix(-4.32054, -4.85967, t);
  c = clamp(c, 1e-6, 1.0);
  float x = c < 0.5 ? c : 0.5;
  float l = a / (1.0 + b * pow(x, cc)) + d * x + e;
  if (c < 0.5) {
    return exp(l);
  }
  float x1 = 1.0 - c;
  float l1 = a / (1.0 + b * pow(x1, cc)) + d * x1 + e;
  return exp(2.0 * l - l1);
}

// the fuzz lobe times cos(wi) / cos(wi), from the cosines of wo, wi and their half vector
float openpbrFuzz(float cosO, float cosI, float cosH, float roughness) {
  float r = max(roughness, 0.07);
  float sinH = sqrt(max(1.0 - cosH * cosH, 0.0));
  float d = (2.0 + 1.0 / r) * pow(sinH, 1.0 / r) / (2.0 * OPENPBR_PI);
  float g = 1.0 / (1.0 + openpbrFuzzLambda(cosO, r) + openpbrFuzzLambda(cosI, r));
  return d * g / (4.0 * cosO);
}

// an isotropic GGX lobe D * G2 / (4 cos(wo)) from cosines; for the coat, and for rasterizers
// that shade without a tangent frame
float openpbrGgxReflectionIso(float cosO, float cosI, float cosH, float alpha) {
  float a2 = alpha * alpha;
  float d = cosH * cosH * (a2 - 1.0) + 1.0;
  float lo = 0.5 * (sqrt(1.0 + a2 * (1.0 - cosO * cosO) / max(cosO * cosO, 1e-12)) - 1.0);
  float li = 0.5 * (sqrt(1.0 + a2 * (1.0 - cosI * cosI) / max(cosI * cosI, 1e-12)) - 1.0);
  return a2 / (OPENPBR_PI * d * d) / (1.0 + lo + li) / (4.0 * cosO);
}

// ---- layering ----

// transmittance of one pass through a coat of `color` and IOR `eta` at external cosine mu;
// coat_color is the transmittance of the two passes at normal incidence
vec3 openpbrCoatTransmittance(vec3 color, float eta, float mu) {
  float mut = sqrt(max(1.0 - (1.0 - mu * mu) / (eta * eta), 1e-8));
  return pow(max(color, vec3(1e-6)), vec3(0.5 / mut));
}

bool openpbrHasLayers(OpenPBR m) { return m.coatWeight > 0.0 || m.fuzzWeight > 0.0; }

// what the fuzz and the coat let through to the base, for light leaving toward wo after
// crossing the coat at external cosine muI
vec3 openpbrUnderLayers(OpenPBR m, float muO, float muI) {
  float fuzz = 1.0 - m.fuzzWeight * openpbrFuzzAlbedo(muO, m.fuzzRoughness);
  vec3 coat = openpbrCoatTransmittance(m.coatColor, m.coatEta, muO) *
              openpbrCoatTransmittance(m.coatColor, m.coatEta, muI) *
              (1.0 - openpbrFresnel(muO, m.coatEta));
  return fuzz * mix(vec3(1.0), coat, m.coatWeight);
}

// the factor of emission from the base seen at cosine muO
vec3 openpbrEmissionFactor(OpenPBR m, float muO) {
  if (m.interior) {
    return vec3(1.0);
  }
  float fuzz = 1.0 - m.fuzzWeight * openpbrFuzzAlbedo(muO, m.fuzzRoughness);
  vec3 coat = openpbrCoatTransmittance(m.coatColor, m.coatEta, muO) *
              (1.0 - openpbrFresnel(muO, m.coatEta));
  return fuzz * mix(vec3(1.0), coat, m.coatWeight);
}

// the fuzz and coat lobes times cos(wi), from the cosines of wo and wi with the normal and
// with their half vector h; zero without layers
vec3 openpbrLayerLobes(OpenPBR m, float cosO, float cosI, float cosH, float cosOH) {
  vec3 f = vec3(0.0);
  if (m.fuzzWeight > 0.0) {
    f += m.fuzzWeight * m.fuzzColor * openpbrFuzz(cosO, cosI, cosH, m.fuzzRoughness);
  }
  if (m.coatWeight > 0.0) {
    float fuzzAbove = 1.0 - m.fuzzWeight * openpbrFuzzAlbedo(cosO, m.fuzzRoughness);
    f += fuzzAbove * m.coatWeight * openpbrFresnel(cosOH, m.coatEta) *
         openpbrGgxReflectionIso(cosO, cosI, cosH, m.coatAlpha);
  }
  return f;
}

// ---- evaluation ----

// the diffuse lobe alone, times cos(wi), for wi above the surface (the base's Lambertian lobe
// under the layers; zero inside a body)
vec3 openpbrEvalDiffuse(OpenPBR m, vec3 wo, vec3 wi) {
  if (wo.z <= 0.0 || wi.z <= 0.0 || m.interior) {
    return vec3(0.0);
  }
  float albedo = openpbrDielectricAlbedo(wo.z, m.alpha, m.baseEta);
  return openpbrUnderLayers(m, wo.z, wi.z) *
         ((1.0 - m.metallic) * (1.0 - m.transmission) * (1.0 - albedo)) * m.base *
         (wi.z / OPENPBR_PI);
}

// BSDF times cos(wi) for wi above the surface, split into the base diffuse lobe and the
// remaining (specular, coat, fuzz) lobes so callers do not evaluate the layers twice.
void openpbrEvalReflectionSplit(OpenPBR m, vec3 wo, vec3 wi, out vec3 diffuse,
                                out vec3 specular) {
  diffuse = vec3(0.0);
  specular = vec3(0.0);
  if (wo.z <= 0.0 || wi.z <= 0.0) {
    return;
  }
  vec3 h = normalize(wo + wi);
  float oh = max(dot(wo, h), 1e-6);
  float spec = openpbrGgxReflection(wo, wi, h, m.alpha);
  if (m.interior) {
    specular = vec3(openpbrFresnel(oh, m.eta) * spec);
    return;
  }
  vec3 under = openpbrUnderLayers(m, wo.z, wi.z);
  vec3 f = openpbrLayerLobes(m, wo.z, wi.z, h.z, oh);
  vec3 baseSpec =
      m.metallic * openpbrMetalFresnel(oh, m.base, m.specularColor, m.specularWeight) * spec;
  float dielectric = 1.0 - m.metallic;
  if (dielectric > 0.0) {
    baseSpec += dielectric * m.specularColor * (openpbrFresnel(oh, m.baseEta) * spec);
    float albedo = openpbrDielectricAlbedo(wo.z, m.alpha, m.baseEta);
    diffuse = under * (dielectric * (1.0 - m.transmission) * (1.0 - albedo)) * m.base *
              (wi.z / OPENPBR_PI);
  }
  specular = f + under * baseSpec;
}

// BSDF times cos(wi) for wi above the surface
vec3 openpbrEvalReflection(OpenPBR m, vec3 wo, vec3 wi) {
  vec3 diffuse, specular;
  openpbrEvalReflectionSplit(m, wo, wi, diffuse, specular);
  return diffuse + specular;
}

// the transmission lobe times |cos(wi)| for wi below the surface, without its lobe weight
float openpbrTransmissionLobe(OpenPBR m, vec3 wo, vec3 wi) {
  if (m.thinWalled) {
    // a thin sheet: the rough reflection mirrored through the surface, no refraction
    vec3 wr = vec3(wi.xy, -wi.z);
    vec3 h = normalize(wo + wr);
    return (1.0 - openpbrFresnel(dot(wo, h), m.baseEta)) *
           openpbrGgxReflection(wo, wr, h, m.alpha);
  }
  vec3 hv = wo + wi * m.eta;
  float hLen2 = dot(hv, hv);
  if (hLen2 <= 1e-12) {
    return 0.0;
  }
  vec3 h = hv * inversesqrt(hLen2);
  h = h.z < 0.0 ? -h : h;
  float oh = dot(wo, h);
  float ih = dot(wi, h);
  if (oh <= 0.0 || ih >= 0.0) {
    return 0.0;
  }
  float denom = ih + oh / m.eta;
  float jacobian = abs(ih) / (denom * denom); // dh / dwi
  // Match the exterior reflection Fresnel (m.baseEta) so F + (1 - F) = 1 under coat and
  // specular_weight; inside a body openpbrSurface sets m.baseEta = m.eta for exact TIR.
  return openpbrGgxD(h, m.alpha) * openpbrGgxG2(wo, wi, m.alpha) *
         (1.0 - openpbrFresnel(oh, m.baseEta)) * oh * jacobian / (wo.z * m.eta * m.eta);
}

// what the far surface's coat and fuzz let through when light leaves a body, at external cosine
// mu: coat_color tints both passes of a solid body, the entry one at the entry vertex and this one
vec3 openpbrExitLayers(OpenPBR m, float mu) {
  if (!m.interior) {
    return vec3(1.0);
  }
  float fuzz = 1.0 - m.exitFuzzWeight * openpbrFuzzAlbedo(mu, m.exitFuzzRoughness);
  vec3 coat = openpbrCoatTransmittance(m.exitCoatColor, m.exitCoatEta, mu) *
              (1.0 - openpbrFresnel(mu, m.exitCoatEta));
  return fuzz * mix(vec3(1.0), coat, m.exitCoatWeight);
}

// the weight of the transmission lobe; light entering also takes the interface tint
vec3 openpbrTransmissionWeight(OpenPBR m, vec3 wo, vec3 wi) {
  if (m.interior) {
    // leaving the body through the far surface: the entry pass is already counted by
    // openpbrEmissionFactor(wo.z) at the entry vertex, so this one completes coat_color's two
    // passes (and dims the light by that surface's Fresnel and fuzz)
    return openpbrExitLayers(m, abs(wi.z));
  }
  // A solid body crosses the coat once on entry at external cosine wo.z; a thin-walled sheet
  // crosses both faces at external cosines wo.z and |wi.z|.
  vec3 under = m.thinWalled ? openpbrUnderLayers(m, wo.z, abs(wi.z))
                            : openpbrEmissionFactor(m, wo.z);
  return under * ((1.0 - m.metallic) * m.transmission) * m.transmissionTint;
}

// ---- sampling ----

struct OpenPBRLobes {
  float fuzz;         // cosine-weighted
  float coat;         // coat GGX reflection
  float specular;     // base GGX reflection (metal and dielectric)
  float diffuse;      // cosine-weighted
  float transmission; // base GGX transmission
};

// lobe selection probabilities: each lobe's estimated albedo toward wo, every lobe that can
// contribute kept at 10% or more of the total
OpenPBRLobes openpbrLobes(OpenPBR m, vec3 wo) {
  OpenPBRLobes p;
  if (m.interior) {
    float fr = openpbrFresnel(wo.z, m.eta);
    p.fuzz = 0.0;
    p.coat = 0.0;
    p.diffuse = 0.0;
    p.specular = clamp(fr, 0.1, 0.9);
    p.transmission = 1.0 - p.specular;
    return p;
  }
  float fuzzE = m.fuzzWeight * openpbrFuzzAlbedo(wo.z, m.fuzzRoughness);
  float fc = openpbrFresnel(wo.z, m.coatEta);
  vec3 coatThrough = openpbrCoatTransmittance(m.coatColor, m.coatEta, wo.z);
  float under = (1.0 - fuzzE) *
                mix(1.0, openpbrLuminance(coatThrough) * (1.0 - fc), m.coatWeight);
  float baseAlbedo = openpbrDielectricAlbedo(wo.z, m.alpha, m.baseEta);
  float dielectric = 1.0 - m.metallic;
  p.fuzz = fuzzE * openpbrLuminance(m.fuzzColor);
  p.coat = (1.0 - fuzzE) * m.coatWeight * fc;
  float metalF = openpbrLuminance(
      openpbrMetalFresnel(wo.z, m.base, m.specularColor, m.specularWeight));
  if (m.specularWeight > 0.0) {
    // A black metal at exact normal incidence has F(1) = 0, but rough microfacets still reflect
    // at grazing half-angles: keep a small floor so the specular lobe stays sampled.
    metalF = max(metalF, 0.01);
  }
  p.specular = under * (m.metallic * metalF +
                        dielectric * baseAlbedo * openpbrLuminance(m.specularColor));
  p.diffuse = under * dielectric * (1.0 - m.transmission) * (1.0 - baseAlbedo) *
              openpbrLuminance(m.base);
  p.transmission = under * dielectric * m.transmission * (1.0 - baseAlbedo) *
                   max(openpbrLuminance(m.transmissionTint), 0.05);
  float total = p.fuzz + p.coat + p.specular + p.diffuse + p.transmission;
  if (total <= 0.0) {
    p.fuzz = p.coat = p.diffuse = p.transmission = 0.0;
    p.specular = 1.0;
    return p;
  }
  float floorP = 0.1 * total;
  p.fuzz = p.fuzz > 0.0 ? max(p.fuzz, floorP) : 0.0;
  p.coat = p.coat > 0.0 ? max(p.coat, floorP) : 0.0;
  p.specular = p.specular > 0.0 ? max(p.specular, floorP) : 0.0;
  p.diffuse = p.diffuse > 0.0 ? max(p.diffuse, floorP) : 0.0;
  p.transmission = p.transmission > 0.0 ? max(p.transmission, floorP) : 0.0;
  total = p.fuzz + p.coat + p.specular + p.diffuse + p.transmission;
  p.fuzz /= total;
  p.coat /= total;
  p.specular /= total;
  p.diffuse /= total;
  p.transmission /= total;
  return p;
}

// solid-angle pdf of sampling wi above the surface
float openpbrPdfReflection(OpenPBR m, OpenPBRLobes p, vec3 wo, vec3 wi) {
  if (wo.z <= 0.0 || wi.z <= 0.0) {
    return 0.0;
  }
  vec3 h = normalize(wo + wi);
  float pdf = (p.fuzz + p.diffuse) * wi.z / OPENPBR_PI +
              p.specular * openpbrGgxReflectionPdf(wo, h, m.alpha);
  if (p.coat > 0.0) {
    pdf += p.coat * openpbrGgxReflectionPdf(wo, h, vec2(m.coatAlpha));
  }
  return pdf;
}

// solid-angle pdf of the transmission lobe sampling wi below the surface
float openpbrPdfTransmission(OpenPBR m, vec3 wo, vec3 wi) {
  if (m.thinWalled) {
    vec3 wr = vec3(wi.xy, -wi.z);
    return openpbrGgxReflectionPdf(wo, normalize(wo + wr), m.alpha);
  }
  vec3 hv = wo + wi * m.eta;
  float hLen2 = dot(hv, hv);
  if (hLen2 <= 1e-12) {
    return 0.0;
  }
  vec3 h = hv * inversesqrt(hLen2);
  h = h.z < 0.0 ? -h : h;
  float oh = dot(wo, h);
  float ih = dot(wi, h);
  if (oh <= 0.0 || ih >= 0.0) {
    return 0.0;
  }
  float denom = ih + oh / m.eta;
  return openpbrGgxG1(wo, m.alpha) * oh * openpbrGgxD(h, m.alpha) / wo.z * abs(ih) /
         (denom * denom);
}

struct OpenPBRSample {
  vec3 wi;
  vec3 weight;        // BSDF * |cos(wi)| / pdf; zero when the sample is lost
  vec3 diffuseWeight; // the diffuse lobe's part of `weight`
  bool transmitted;   // wi crossed the surface
};

// one sample; u in [0, 1)^3
OpenPBRSample openpbrSample(OpenPBR m, vec3 wo, vec3 u) {
  OpenPBRSample s;
  s.weight = vec3(0.0);
  s.diffuseWeight = vec3(0.0);
  s.transmitted = false;
  OpenPBRLobes p = openpbrLobes(m, wo);
  float x = u.x;
  if (x < p.transmission) {
    vec3 h = openpbrSampleGgxVisible(wo, m.alpha, u.yz);
    if (m.thinWalled) {
      vec3 wr = reflect(-wo, h);
      s.wi = vec3(wr.xy, -wr.z);
    } else {
      s.wi = refract(-wo, h, 1.0 / m.eta);
      if (dot(s.wi, s.wi) == 0.0) {
        return s; // total internal reflection: the reflection lobes cover that direction
      }
    }
    s.transmitted = true;
    float pdf = p.transmission * openpbrPdfTransmission(m, wo, s.wi);
    if (s.wi.z < 0.0 && pdf > 0.0) {
      s.weight = openpbrTransmissionWeight(m, wo, s.wi) * openpbrTransmissionLobe(m, wo, s.wi) /
                 pdf;
    }
    return s;
  }
  x -= p.transmission;
  if (x < p.fuzz + p.diffuse) {
    float r = sqrt(u.y);
    float phi = 2.0 * OPENPBR_PI * u.z;
    s.wi = vec3(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u.y, 0.0)));
  } else if (x < p.fuzz + p.diffuse + p.coat) {
    s.wi = reflect(-wo, openpbrSampleGgxVisible(wo, vec2(m.coatAlpha), u.yz));
  } else {
    s.wi = reflect(-wo, openpbrSampleGgxVisible(wo, m.alpha, u.yz));
  }
  float pdf = openpbrPdfReflection(m, p, wo, s.wi);
  if (s.wi.z > 0.0 && pdf > 0.0) {
    vec3 diffuse, specular;
    openpbrEvalReflectionSplit(m, wo, s.wi, diffuse, specular);
    s.weight = (diffuse + specular) / pdf;
    s.diffuseWeight = diffuse / pdf;
  }
  return s;
}

// ---- the shading parameters of a material ----

// `base`, `metallic`, `roughness` and `transmission` have the material's textures applied;
// `interior`: wo is inside the body of a translucent, not thin-walled material
//
// The ray tracing renderer defines SAPIEN_NO_COAT, SAPIEN_NO_FUZZ, SAPIEN_NO_TRANSMISSION and
// SAPIEN_NO_ANISOTROPY when no material of the scene uses that feature: the parameter then takes
// the value every material has, which leaves the result unchanged and lets the compiler drop
// the lobe. The smaller shaders run much faster.
OpenPBR openpbrSurface(Material mat, vec3 base, float metallic, float roughness,
                       float transmission, bool interior) {
#ifdef SAPIEN_NO_COAT
  float coatWeight = 0.0;
#else
  float coatWeight = clamp(mat.coatWeight, 0.0, 1.0);
#endif
#ifdef SAPIEN_NO_FUZZ
  float fuzzWeight = 0.0;
#else
  float fuzzWeight = clamp(mat.fuzzWeight, 0.0, 1.0);
#endif
#ifdef SAPIEN_NO_TRANSMISSION
  // thin walls only change how light passes through
  transmission = 0.0;
  bool thinWalled = false;
#else
  bool thinWalled = mat.thinWalled != 0;
#endif
#ifdef SAPIEN_NO_ANISOTROPY
  float anisotropy = 0.0;
#else
  float anisotropy = clamp(mat.specularAnisotropy, 0.0, 1.0);
#endif
  OpenPBR m;
  m.base = clamp(mat.baseWeight * base, 0.0, 1.0);
  m.metallic = clamp(metallic, 0.0, 1.0);
  m.specularColor = clamp(mat.specularColor, 0.0, 1.0);
  m.specularWeight = max(mat.specularWeight, 0.0);
  m.thinWalled = thinWalled;
  m.transmission = clamp(transmission, 0.0, 1.0);
  m.interior = interior && !m.thinWalled && m.transmission > 0.0;
  m.coatWeight = m.interior ? 0.0 : coatWeight;
  m.coatColor = clamp(mat.coatColor, 0.0, 1.0);
  m.coatEta = max(mat.coatIor, 1.0);
  float coatRoughness = clamp(mat.coatRoughness, 0.0, 1.0);
  m.coatAlpha = max(coatRoughness * coatRoughness, OPENPBR_MIN_ALPHA);
  m.fuzzWeight = m.interior ? 0.0 : fuzzWeight;
  m.fuzzColor = clamp(mat.fuzzColor, 0.0, 1.0);
  m.fuzzRoughness = clamp(mat.fuzzRoughness, 0.0, 1.0);

  // the coat roughens the base: convolve the two lobes' slope variances
  float r = clamp(roughness, 0.0, 1.0);
  float c4 = coatRoughness * coatRoughness * coatRoughness * coatRoughness;
  r = mix(r, pow(min(1.0, r * r * r * r + 2.0 * c4), 0.25), m.coatWeight);
  m.alpha = openpbrAlpha(r, anisotropy);

  // The base's IOR ratio against the medium above it: against the coat where the coat covers the
  // base (OpenPBR's specular_ior_ratio). A coat denser than the base would make the base's
  // Fresnel total-internal-reflect, which no ray entering through the coat can do: the spec
  // inverts that ratio instead of showing the bright ring it would otherwise produce.
  float n = max(mat.ior, 1.0);
  float ratio = n / m.coatEta;
  ratio = ratio < 1.0 ? 1.0 / ratio : ratio;
  m.baseEta = openpbrModulatedEta(mix(n, ratio, m.coatWeight), m.specularWeight);
  // Refraction and the 1 / eta^2 radiance scaling use the physical bulk IOR ratio entering and
  // leaving a body: specular_weight and the coat modulate Fresnel (m.baseEta), not Snell's law.
  float refraction = openpbrRefractionEta(n);
  m.eta = m.interior ? 1.0 / refraction : refraction;
  // inside a body the coat and fuzz belong to the far surface, where the light leaves
  m.exitCoatColor = m.coatColor;
  m.exitCoatEta = m.coatEta;
  m.exitCoatWeight = coatWeight;
  m.exitFuzzWeight = fuzzWeight;
  m.exitFuzzRoughness = m.fuzzRoughness;
  if (m.interior) {
    m.baseEta = m.eta; // the bare interface seen from inside the body
  }

  // transmission_depth 0 (or a thin wall) tints at the surface; otherwise the medium absorbs
  m.transmissionTint = (m.thinWalled || mat.transmissionDepth <= 0.0)
                           ? clamp(mat.transmissionColor, 0.0, 1.0)
                           : vec3(1.0);
  // glTF KHR_materials_transmission tints the transmitted light by base_color (factor and
  // texture). It replaces transmission_color, which the volume path uses for attenuation.
  if (mat.transmissionTintByBaseColor != 0) {
    m.transmissionTint = clamp(base, 0.0, 1.0);
  }
  return m;
}

// a plain rough dielectric without coat or fuzz, for geometry that has no material record
OpenPBR openpbrDielectric(vec3 base, float roughness, float ior, float transmission) {
  OpenPBR m;
  m.base = clamp(base, 0.0, 1.0);
  m.metallic = 0.0;
  m.specularColor = vec3(1.0);
  m.specularWeight = 1.0;
  m.eta = openpbrRefractionEta(max(ior, 1.0));
  m.baseEta = m.eta;
  m.alpha = openpbrAlpha(clamp(roughness, 0.0, 1.0), 0.0);
  m.transmission = clamp(transmission, 0.0, 1.0);
  m.transmissionTint = vec3(1.0);
  m.thinWalled = false;
  m.interior = false;
  m.coatWeight = 0.0;
  m.coatColor = vec3(1.0);
  m.coatAlpha = OPENPBR_MIN_ALPHA;
  m.coatEta = 1.5;
  m.fuzzWeight = 0.0;
  m.fuzzColor = vec3(1.0);
  m.fuzzRoughness = 0.5;
  m.exitCoatColor = vec3(1.0);
  m.exitCoatEta = 1.5;
  m.exitCoatWeight = 0.0;
  m.exitFuzzWeight = 0.0;
  m.exitFuzzRoughness = 0.5;
  return m;
}

// absorption coefficient of the interior medium (zero without transmission_depth)
vec3 openpbrAbsorption(Material mat) {
  if (mat.thinWalled != 0 || mat.transmissionDepth <= 0.0) {
    return vec3(0.0);
  }
  return -log(clamp(mat.transmissionColor, vec3(1e-4), vec3(1.0))) / mat.transmissionDepth;
}

#endif
