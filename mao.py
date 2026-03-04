import cv2
import mediapipe as mp
import time
from pyfirmata import Arduino

# ==============================
# CONFIGURAÇÃO
# ==============================

PORTA = 'COM4'  # <<< COLOQUE SUA COM CORRETA

PINOS = {
    "polegar": 3,
    "indicador": 5,
    "medio": 6,
    "anelar": 9,
    "mindinho": 10
}

# ==============================
# INICIALIZA ARDUINO
# ==============================

board = Arduino(PORTA)
time.sleep(2)

servos = {}
for dedo, pino in PINOS.items():
    servos[dedo] = board.get_pin(f'd:{pino}:s')
    servos[dedo].write(90)

# ==============================
# MEDIAPIPE
# ==============================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

# ==============================
# FUNÇÃO PARA MOVER SUAVEMENTE
# ==============================

def mover_suave(servo, atual, destino):
    if abs(destino - atual) > 5:
        servo.write(destino)
        return destino
    return atual

# ==============================
# LOOP PRINCIPAL
# ==============================

angulos = {dedo: 90 for dedo in PINOS}

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resultado = hands.process(rgb)

        if resultado.multi_hand_landmarks:
            for handLms in resultado.multi_hand_landmarks:

                mp_draw.draw_landmarks(
                    frame, handLms, mp_hands.HAND_CONNECTIONS
                )

                dedos_estado = {}

                # Comparação ponta vs articulação
                dedos_estado["polegar"] = handLms.landmark[4].x < handLms.landmark[3].x
                dedos_estado["indicador"] = handLms.landmark[8].y < handLms.landmark[6].y
                dedos_estado["medio"] = handLms.landmark[12].y < handLms.landmark[10].y
                dedos_estado["anelar"] = handLms.landmark[16].y < handLms.landmark[14].y
                dedos_estado["mindinho"] = handLms.landmark[20].y < handLms.landmark[18].y

                for dedo, aberto in dedos_estado.items():
                    angulo_desejado = 180 if aberto else 0
                    angulos[dedo] = mover_suave(
                        servos[dedo],
                        angulos[dedo],
                        angulo_desejado
                    )

        cv2.imshow("Mao Robotica 5 Dedos", frame)

        if cv2.waitKey(1) & 0xFF == 27:
            break

except Exception as e:
    print("Erro:", e)

finally:
    print("Encerrando com segurança...")
    cap.release()
    cv2.destroyAllWindows()
    board.exit()