"""걸음 흔들림이 있는 카메라로 보는 정지 물체 bbox (흔들림 관련 시험에서 사용)."""
import math

from object_detected_info.geometry import rotate_bbox


def bbox_of_static(cam, x_m, d_m, height_m, width_m, yaw_rad, pitch_rad):
    """바닥에 선 (폭 width_m, 높이 height_m) 물체를 카메라가 (yaw, pitch) 돌아가 있을 때 본 bbox. 화면 밖이면 None."""
    if d_m <= 0.5:
        return None
    pts = []
    th = math.radians(cam.pitch_deg) + pitch_rad
    for y_up in (0.0, height_m):
        y = cam.height_m - y_up
        y_c = y * math.cos(math.radians(cam.pitch_deg)) - d_m * math.sin(math.radians(cam.pitch_deg))
        z_c = y * math.sin(math.radians(cam.pitch_deg)) + d_m * math.cos(math.radians(cam.pitch_deg))
        pts.append((cam.cy + cam.fy * y_c / z_c, z_c))
    u1 = cam.cx + cam.fx * (x_m - width_m / 2) / d_m
    u2 = cam.cx + cam.fx * (x_m + width_m / 2) / d_m
    v1, v2 = pts[1][0], pts[0][0]
    del th
    # 카메라가 (yaw, pitch) 돌아가 있을 때 본 위치 = 기준 자세에서 본 위치를 반대로 옮긴 것
    x1, y1, x2, y2 = rotate_bbox(cam, (u1, v1, u2, v2), -yaw_rad, -pitch_rad)
    if x2 < 0 or x1 > cam.image_width or y2 < 0 or y1 > cam.image_height:
        return None
    return [max(0.0, x1), max(0.0, y1), min(float(cam.image_width), x2), min(float(cam.image_height), y2)]
