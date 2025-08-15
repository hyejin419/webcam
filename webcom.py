import cv2
import numpy as np
import sys

# --- 카메라 열기 ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print('카메라를 열 수 없음')
    sys.exit(1)

print('카메라 연결 성공')
print('해상도:', cap.get(cv2.CAP_PROP_FRAME_WIDTH), 'x', cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print('FPS:', cap.get(cv2.CAP_PROP_FPS))

WIN = 'Video Filters + Stickers'
cv2.namedWindow(WIN)

def nothing(_): pass

# ----- 밝기/대비/CLAHE(유지) -----
cv2.createTrackbar('brightness', WIN, 50, 100, nothing)  # -50~+50
cv2.createTrackbar('contrast',   WIN, 50, 100, nothing)  # 0.5~1.5
cv2.createTrackbar('CLAHE',      WIN, 0, 1,   nothing)   # 0/1

flip_lr = False
rotate_90 = False

# ----- 필터 모드(키 입력 전환) -----
MODES = {
    'q': 'original',   # 원본
    'y': 'gray',       # 그레이스케일
    'u': 'blur',       # 평균 블러
    'g': 'gaussian',   # 가우시안 블러
    'm': 'median',     # 미디안 블러
    'i': 'bilateral',  # 바이레터럴
    'c': 'edge',       # Canny 엣지
    'p': 'pencil',     # 연필 스케치
    't': 'cartoon',    # 카툰
    's': 'sepia'       # 세피아
}
current_mode = 'original'

# ----- 필터 기본 파라미터(고정값) -----
DEFAULTS = {
    'ksize': 7,         # 홀수
    'sigma': 1.0,
    'canny_low': 50,
    'canny_high': 150,
    'bil_d': 9,
    'bil_sigma': 75,
}

# ================== 스티커 (함수 없이 즉석 생성) ==================
STICKERS = {1: 'heart', 2: 'star', 3: 'smile'}
current_sticker = 1  # 기본: 하트
STICKER_SIZE  = 90   # 고정 크기(px)
STICKER_ALPHA = 0.90 # 고정 투명도(0~1)
placed_stickers = [] # 각 항목: {'type': str, 'pos': (x,y)}

# (선택) 간단 캐시: 동일 크기/알파에서 도형 생성 1회만 수행
SPRITE_CACHE = {}

def alpha_blend(dst, src_rgba, x, y):
    """src_rgba(HSxWSx4)를 dst(BGR)에 (x,y) 중심으로 합성"""
    h, w = src_rgba.shape[:2]
    top  = max(0, y - h//2); left = max(0, x - w//2)
    bottom = min(dst.shape[0], top + h)
    right  = min(dst.shape[1], left + w)
    # 잘린 영역 보정
    src_top = 0 + (0 if y - h//2 >= 0 else -(y - h//2))
    src_left = 0 + (0 if x - w//2 >= 0 else -(x - w//2))
    src_bottom = src_top + (bottom - top)
    src_right  = src_left + (right - left)
    if bottom <= top or right <= left:
        return dst
    roi = dst[top:bottom, left:right]
    src = src_rgba[src_top:src_bottom, src_left:src_right]
    alpha = src[...,3:4] / 255.0
    rgb = src[...,:3]
    roi[:] = (alpha * rgb + (1 - alpha) * roi).astype(np.uint8)
    return dst

def clamp_odd(val):
    v = max(1, int(val))
    return v if v % 2 == 1 else v + 1

def apply_brightness_contrast(img):
    c = cv2.getTrackbarPos('contrast', WIN)   # 0~100
    b = cv2.getTrackbarPos('brightness', WIN) # 0~100
    alpha = 0.5 + (c - 50) / 100.0
    beta  = (b - 50)
    out = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if cv2.getTrackbarPos('CLAHE', WIN) == 1:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, da = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        l = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge([l, a, da]), cv2.COLOR_LAB2BGR)
    return out

def apply_filter(mode, frame):
    ksize = clamp_odd(DEFAULTS['ksize'])
    sigma = max(0.0, DEFAULTS['sigma'])
    c_lo  = DEFAULTS['canny_low']
    c_hi  = DEFAULTS['canny_high']
    bil_d = max(1, DEFAULTS['bil_d'])
    bil_sigma = max(1, DEFAULTS['bil_sigma'])

    if mode == 'original':
        return frame
    if mode == 'gray':
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if mode == 'blur':
        return cv2.blur(frame, (ksize, ksize))
    if mode == 'gaussian':
        return cv2.GaussianBlur(frame, (ksize, ksize), sigma)
    if mode == 'median':
        return cv2.medianBlur(frame, ksize)
    if mode == 'bilateral':
        return cv2.bilateralFilter(frame, bil_d, bil_sigma, bil_sigma)
    if mode == 'edge':
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.Canny(g, c_lo, c_hi)
    if mode == 'pencil':
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g_blur = cv2.GaussianBlur(g, (ksize, ksize), sigma if sigma > 0 else 0)
        return cv2.divide(g, 255 - g_blur, scale=256)
    if mode == 'cartoon':
        color = cv2.bilateralFilter(frame, 9, 75, 75)
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, c_lo, c_hi)
        edges = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        edges = cv2.bitwise_not(edges)
        return cv2.bitwise_and(color, edges)
    if mode == 'sepia':
        kernel = np.array([[0.272, 0.534, 0.131],
                           [0.349, 0.686, 0.168],
                           [0.393, 0.769, 0.189]])
        sep = cv2.transform(frame, kernel)
        return np.clip(sep, 0, 255).astype(np.uint8)
    return frame

# --- 마우스 콜백: 클릭 위치 저장만 수행 (스티커는 즉석 생성) ---
def on_mouse(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        stype = STICKERS[current_sticker]
        placed_stickers.append({'type': stype, 'pos': (x, y)})

cv2.setMouseCallback(WIN, on_mouse)

print(
    "\n[키 가이드]\n"
    " 1/2/3 : 스티커 선택 (하트/별/스마일)\n"
    " 마우스 왼쪽 클릭 : 현재 스티커를 클릭 위치에 추가(여러 개 누적)\n"
    " Z : 마지막 스티커 제거   |   X : 모든 스티커 제거\n"
    " f : 좌우반전 토글   |   r : 90도 회전 토글   |   h : CLAHE 토글\n"
    " Esc : 종료\n"
    "\n[필터 전환]\n"
    " q: 원본 | y: 그레이 | u: 평균블러 | g: 가우시안 | m: 미디안 | i: 바이레터럴 | c: Canny | p: 연필 | t: 카툰 | s: 세피아\n"
)

# ------------------ 여기부터: 비디오 저장 설정 ------------------
fourcc = cv2.VideoWriter_fourcc(*'XVID')  # mp4 저장 원하면 'mp4v'
fps = cap.get(cv2.CAP_PROP_FPS)
if fps is None or fps <= 0:
    fps = 30.0  # 기본값
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter('output.avi', fourcc, fps, (frame_width, frame_height))
# -------------------------------------------------------------

while True:
    ret, frame = cap.read()
    if not ret:
        print('프레임을 읽을 수 없음')
        break

    # 전처리(밝기/대비, CLAHE)
    frame = apply_brightness_contrast(frame)

    # 좌우반전/회전
    if flip_lr:
        frame = cv2.flip(frame, 1)
    if rotate_90:
        frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

    # 필터 적용
    out_frame = apply_filter(current_mode, frame)
    disp = out_frame if out_frame.ndim == 3 else cv2.cvtColor(out_frame, cv2.COLOR_GRAY2BGR)

    # --- 스티커 합성: 함수 없이 즉석 생성 ---
    for st in placed_stickers:
        stype = st['type']
        x, y = st['pos']

        # 캐시 키
        key = (stype, STICKER_SIZE, STICKER_ALPHA)
        if key in SPRITE_CACHE:
            sprite = SPRITE_CACHE[key].copy()
        else:
            s = max(10, int(STICKER_SIZE))
            sprite = np.zeros((s, s, 4), dtype=np.uint8)

            if stype == 'heart':
                # 하트(기본 버전): 두 원 + 아래 삼각형
                r = s//4
                center1 = (s//2 - r, s//3)
                center2 = (s//2 + r, s//3)
                cv2.circle(sprite, center1, r, (0,0,255, int(255*STICKER_ALPHA)), -1)
                cv2.circle(sprite, center2, r, (0,0,255, int(255*STICKER_ALPHA)), -1)
                pts = np.array([
                    [s//2, s-1],
                    [s//2 + 2*r, s//3 + r//2],
                    [s//2 - 2*r, s//3 + r//2]
                ], np.int32)
                cv2.fillConvexPoly(sprite, pts, (0,0,255, int(255*STICKER_ALPHA)))

            elif stype == 'star':
                # 별: 오각별(비볼록) — fillPoly 사용 + 외곽선
                cx, cy = s // 2, s // 2
                R, r = s * 0.48, s * 0.20
                pts = []
                for i in range(10):
                    ang = np.deg2rad(-90 + i * 36)
                    rad = R if i % 2 == 0 else r
                    pts.append([int(cx + rad * np.cos(ang)),
                                int(cy + rad * np.sin(ang))])
                pts = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(sprite, [pts], (0, 255, 255, int(255 * STICKER_ALPHA)))
                cv2.polylines(sprite, [pts], True, (0, 0, 0, int(255 * STICKER_ALPHA)),
                              thickness=max(1, s // 50), lineType=cv2.LINE_AA)

            elif stype == 'smile':
                # 스마일: 얼굴/눈/입
                cv2.circle(sprite, (s//2, s//2), int(s*0.45), (255,255,0, int(255*STICKER_ALPHA)), -1)
                eye_r = max(1, s//20)
                cv2.circle(sprite, (int(s*0.35), int(s*0.4)), eye_r, (0,0,0,255), -1)
                cv2.circle(sprite, (int(s*0.65), int(s*0.4)), eye_r, (0,0,0,255), -1)
                cv2.ellipse(sprite, (s//2, int(s*0.58)), (int(s*0.22), int(s*0.15)),
                            0, 10, 170, (0,0,0,255), max(1, s//50))

            SPRITE_CACHE[key] = sprite.copy()

        # 합성
        disp = alpha_blend(disp, sprite, x, y)

    # 화면 정보
    info1 = f'Mode: {current_mode}'
    info2 = f'Sticker: {STICKERS[current_sticker]} | count={len(placed_stickers)}'
    cv2.putText(disp, info1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(disp, info1, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)
    cv2.putText(disp, info2, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,0), 3, cv2.LINE_AA)
    cv2.putText(disp, info2, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)

    # 화면 출력
    cv2.imshow(WIN, disp)

    # ----- 영상 저장: 회전 토글 등으로 크기 바뀌어도 문제 없게 리사이즈 후 저장 -----
    if disp.shape[1] != frame_width or disp.shape[0] != frame_height:
        disp_to_save = cv2.resize(disp, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
    else:
        disp_to_save = disp
    out.write(disp_to_save)
    # ---------------------------------------------------------------------------

    # 키 입력 처리
    key = cv2.waitKey(1) & 0xFF
    if key == 27:      # ESC → 종료
        break
    elif key == ord('f'):
        flip_lr = not flip_lr
    elif key == ord('r'):
        rotate_90 = not rotate_90
    elif key == ord('h'):
        cur = cv2.getTrackbarPos('CLAHE', WIN)
        cv2.setTrackbarPos('CLAHE', WIN, 0 if cur == 1 else 1)

    # --- 스티커 선택/관리 ---
    elif key == ord('1'):
        current_sticker = 1
    elif key == ord('2'):
        current_sticker = 2
    elif key == ord('3'):
        current_sticker = 3
    elif key == ord('z'):
        if placed_stickers:
            placed_stickers.pop()
    elif key == ord('x'):
        placed_stickers.clear()

    # --- 필터 전환 ---
    elif chr(key) in MODES:
        current_mode = MODES[chr(key)]


cap.release()
out.release()  
cv2.destroyAllWindows()
