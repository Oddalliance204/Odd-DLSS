; Exact ABI-preserving x64 tail-jump forwarders for all non-intercepted _nvngx.dll exports.
; Lazy-loads real system _nvngx.dll on first call (never inside DllMain!) without modifying
; any integer, XMM, or stack arguments.

EXTERN bpk_resolve_real_export:PROC
EXTERN g_real_export_ptrs:QWORD

.code

; Common lazy-resolve trampoline: r10d = export index (0..74)
bpk_forward_common PROC
    lea     rax, g_real_export_ptrs
    mov     rax, QWORD PTR [rax + r10 * 8]
    test    rax, rax
    jz      slow_resolve
    jmp     rax

slow_resolve:
    ; Preserve all volatile argument registers (rcx, rdx, r8, r9, xmm0..xmm3)
    ; On entry RSP % 16 == 8 (return address on stack).
    ; Subtract 0x88 (136 bytes) -> RSP % 16 == 0, with 0x20 shadow space + 0x60 save area + 8 pad.
    sub     rsp, 88h
    mov     QWORD PTR [rsp + 20h], rcx
    mov     QWORD PTR [rsp + 28h], rdx
    mov     QWORD PTR [rsp + 30h], r8
    mov     QWORD PTR [rsp + 38h], r9
    movdqu  XMMWORD PTR [rsp + 40h], xmm0
    movdqu  XMMWORD PTR [rsp + 50h], xmm1
    movdqu  XMMWORD PTR [rsp + 60h], xmm2
    movdqu  XMMWORD PTR [rsp + 70h], xmm3

    mov     ecx, r10d
    call    bpk_resolve_real_export

    movdqu  xmm3, XMMWORD PTR [rsp + 70h]
    movdqu  xmm2, XMMWORD PTR [rsp + 60h]
    movdqu  xmm1, XMMWORD PTR [rsp + 50h]
    movdqu  xmm0, XMMWORD PTR [rsp + 40h]
    mov     r9,  QWORD PTR [rsp + 38h]
    mov     r8,  QWORD PTR [rsp + 30h]
    mov     rdx, QWORD PTR [rsp + 28h]
    mov     rcx, QWORD PTR [rsp + 20h]
    add     rsp, 88h

    test    rax, rax
    jz      missing_export
    jmp     rax

missing_export:
    mov     eax, 0BAD00001h ; NVSDK_NGX_Result_FAIL_FeatureNotSupported
    ret
bpk_forward_common ENDP

FWD_STUB MACRO sym_name, idx
PUBLIC sym_name
sym_name PROC
    mov     r10d, idx
    jmp     bpk_forward_common
sym_name ENDP
ENDM

; Indices MUST match kExportNames[] in src/blackwell_presetk_nvngx.cpp!
FWD_STUB NVSDK_NGX_CUDA_AllocateParameters, 0
FWD_STUB NVSDK_NGX_CUDA_CreateFeature, 1
FWD_STUB NVSDK_NGX_CUDA_CreateFeature1, 2
FWD_STUB NVSDK_NGX_CUDA_DestroyParameters, 3
FWD_STUB NVSDK_NGX_CUDA_EvaluateFeature, 4
FWD_STUB NVSDK_NGX_CUDA_GetCapabilityParameters, 5
FWD_STUB NVSDK_NGX_CUDA_GetDeviceCapabilityParameters, 6
FWD_STUB NVSDK_NGX_CUDA_GetFeatureRequirements, 7
FWD_STUB NVSDK_NGX_CUDA_GetParameters, 8
FWD_STUB NVSDK_NGX_CUDA_GetScratchBufferSize, 9
FWD_STUB NVSDK_NGX_CUDA_Init, 10
FWD_STUB NVSDK_NGX_CUDA_Init_Ext, 11
FWD_STUB NVSDK_NGX_CUDA_Init_Ext1, 12
FWD_STUB NVSDK_NGX_CUDA_Init_ProjectID, 13
FWD_STUB NVSDK_NGX_CUDA_ReleaseFeature, 14
FWD_STUB NVSDK_NGX_CUDA_Shutdown, 15
FWD_STUB NVSDK_NGX_CUDA_Shutdown1, 16

FWD_STUB NVSDK_NGX_D3D11_AllocateParameters, 17
; 18 = D3D11_CreateFeature (intercepted)
FWD_STUB NVSDK_NGX_D3D11_DestroyParameters, 19
; 20 = D3D11_EvaluateFeature (intercepted)
; 21 = D3D11_GetCapabilityParameters (intercepted)
; 22 = D3D11_GetDeviceCapabilityParameters (intercepted)
FWD_STUB NVSDK_NGX_D3D11_GetFeatureRequirements, 23
; 24 = D3D11_GetParameters (intercepted)
FWD_STUB NVSDK_NGX_D3D11_GetScratchBufferSize, 25
; 26 = D3D11_Init (intercepted)
; 27 = D3D11_Init_Ext (intercepted)
; 28 = D3D11_Init_ProjectID (intercepted)
; 29 = D3D11_ReleaseFeature (intercepted)
; 30 = D3D11_Shutdown (intercepted)
; 31 = D3D11_Shutdown1 (intercepted)

FWD_STUB NVSDK_NGX_D3D12_AllocateParameters, 32
; 33 = D3D12_CreateFeature (intercepted)
FWD_STUB NVSDK_NGX_D3D12_DestroyParameters, 34
; 35 = D3D12_EvaluateFeature (intercepted)
; 36 = D3D12_GetCapabilityParameters (intercepted)
; 37 = D3D12_GetDeviceCapabilityParameters (intercepted)
; 38 = D3D12_GetFeatureRequirements (intercepted)
; 39 = D3D12_GetParameters (intercepted)
FWD_STUB NVSDK_NGX_D3D12_GetScratchBufferSize, 40
; 41 = D3D12_Init (intercepted)
; 42 = D3D12_Init_Ext (intercepted)
; 43 = D3D12_Init_ProjectID (intercepted)
; 44 = D3D12_ReleaseFeature (intercepted)
; 45 = D3D12_Shutdown (intercepted)
; 46 = D3D12_Shutdown1 (intercepted)

FWD_STUB NVSDK_NGX_OTA_UPDATES_CheckForUpdate, 47
FWD_STUB NVSDK_NGX_OTA_UPDATES_GetPath, 48
FWD_STUB NVSDK_NGX_OTA_UPDATES_Install, 49
FWD_STUB NVSDK_NGX_OTA_UPDATES_Register, 50
FWD_STUB NVSDK_NGX_OTA_UPDATES_Unregister, 51
FWD_STUB NVSDK_NGX_OTA_UPDATES_Update, 52
FWD_STUB NVSDK_NGX_UpdateFeature, 53

FWD_STUB NVSDK_NGX_VULKAN_AllocateParameters, 54
FWD_STUB NVSDK_NGX_VULKAN_CreateFeature, 55
FWD_STUB NVSDK_NGX_VULKAN_CreateFeature1, 56
FWD_STUB NVSDK_NGX_VULKAN_DestroyParameters, 57
FWD_STUB NVSDK_NGX_VULKAN_EvaluateFeature, 58
FWD_STUB NVSDK_NGX_VULKAN_GetCapabilityParameters, 59
FWD_STUB NVSDK_NGX_VULKAN_GetDeviceCapabilityParameters, 60
FWD_STUB NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements, 61
FWD_STUB NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements, 62
FWD_STUB NVSDK_NGX_VULKAN_GetFeatureRequirements, 63
FWD_STUB NVSDK_NGX_VULKAN_GetParameters, 64
FWD_STUB NVSDK_NGX_VULKAN_GetScratchBufferSize, 65
FWD_STUB NVSDK_NGX_VULKAN_Init, 66
FWD_STUB NVSDK_NGX_VULKAN_Init_Ext, 67
FWD_STUB NVSDK_NGX_VULKAN_Init_Ext2, 68
FWD_STUB NVSDK_NGX_VULKAN_Init_ProjectID, 69
FWD_STUB NVSDK_NGX_VULKAN_Init_ProjectID_Ext, 70
FWD_STUB NVSDK_NGX_VULKAN_ReleaseFeature, 71
FWD_STUB NVSDK_NGX_VULKAN_RequiredExtensions, 72
FWD_STUB NVSDK_NGX_VULKAN_Shutdown, 73
FWD_STUB NVSDK_NGX_VULKAN_Shutdown1, 74

END
