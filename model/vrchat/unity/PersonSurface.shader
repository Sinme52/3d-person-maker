// The skin, clothes and hair of a realistic figure: Unity's own lighting, seen from both sides, with holes where the picture is clear.
Shader "3D Person Maker/Person"
{
    Properties
    {
        _Color ("Color", Color) = (1,1,1,1)
        _MainTex ("Picture", 2D) = "white" {}
        [Normal] _BumpMap ("Folds", 2D) = "bump" {}
        _BumpScale ("Folds strength", Range(0,2)) = 1
        _MetallicGlossMap ("Metal (R), sky kept out (G), smoothness (A)", 2D) = "white" {}
        _Metallic ("Metal", Range(0,1)) = 1
        _Glossiness ("Smoothness", Range(0,1)) = 1
        _Shut ("Sky kept out", Range(0,1)) = 0
        _Cutoff ("Cutoff", Range(-0.01,1)) = -0.01
        [Enum(UnityEngine.Rendering.CullMode)] _Cull ("Hide sides", Int) = 0
    }
    SubShader
    {
        Tags { "RenderType"="TransparentCutout" "Queue"="AlphaTest" "VRCFallback"="DoubleSidedCutout" }
        Cull [_Cull]
        AlphaToMask On      // soft edges of the hair, as far as the picture is smoothed (MSAA)
        CGPROGRAM
        #pragma surface surf Standard fullforwardshadows addshadow keepalpha
        #pragma target 3.0
        sampler2D _MainTex, _BumpMap, _MetallicGlossMap;
        half4 _Color; half _BumpScale, _Metallic, _Glossiness, _Shut, _Cutoff;
        struct Input { float2 uv_MainTex; float side : VFACE; };
        void surf (Input IN, inout SurfaceOutputStandard o)
        {
            half4 c = tex2D(_MainTex, IN.uv_MainTex) * _Color; half a = _Cutoff < 0 ? 1 : saturate((c.a - _Cutoff) / max(fwidth(c.a), .0001) + .5); clip(a - .01);
            half4 m = tex2D(_MetallicGlossMap, IN.uv_MainTex);
            o.Albedo = c.rgb; o.Metallic = m.r * _Metallic; o.Smoothness = m.a * _Glossiness; o.Occlusion = 1 - m.g * _Shut; o.Alpha = a;
            o.Normal = UnpackScaleNormal(tex2D(_BumpMap, IN.uv_MainTex), _BumpScale); o.Normal.z *= IN.side < 0 ? -1 : 1;
        }
        ENDCG
    }
    FallBack "Standard"
}
