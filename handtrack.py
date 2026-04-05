import cv2
import mediapipe as mp
import pyautogui
import math
import sys

def start_prompt():
    choice = input("Start AI Virtual Mouse? (y/n): ").strip().lower()
    if choice != 'y':
        print("Exiting... maybe next time.")
        sys.exit()

def initialize():
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1,min_detection_confidence=0.7,min_tracking_confidence=0.7)
    screen_width,screen_height = pyautogui.size()
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Error: Camera could not be opened.")
        sys.exit()
    return hands, mp_hands, mp_drawing, screen_width, screen_height, camera

def main():
    start_prompt()
    hands, mp_hands, mp_drawing, screen_width, screen_height, camera = initialize()
    clicking = False

    while True:
        ret,image = camera.read()
        if not ret or image is None:
            print("Error: Failed to grab frame.")
            break

        image = cv2.flip(image,1)
        image_height,image_width,_ = image.shape
        rgb_image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        output_hands = hands.process(rgb_image)
        all_hands = output_hands.multi_hand_landmarks

        if all_hands:
            for hand in all_hands:
                mp_drawing.draw_landmarks(image,hand,mp_hands.HAND_CONNECTIONS)
                thumb_x,thumb_y = 0,0
                index_x,index_y = 0,0

                for id,lm in enumerate(hand.landmark):
                    x = int(lm.x*image_width)
                    y = int(lm.y*image_height)

                    if id==8:
                        index_x,index_y = x,y
                        mouse_x = int(screen_width/image_width*x)
                        mouse_y = int(screen_height/image_height*y)
                        pyautogui.moveTo(mouse_x,mouse_y)
                        cv2.circle(image,(x,y),10,(0,255,255),-1)

                    if id==4:
                        thumb_x,thumb_y = x,y
                        cv2.circle(image,(x,y),10,(255,0,255),-1)

                distance = math.hypot(thumb_x-index_x,thumb_y-index_y)

                if distance < 30:
                    if not clicking:
                        pyautogui.click()
                        clicking = True
                else:
                    clicking = False

        cv2.imshow("AI Virtual Mouse",image)

        if cv2.waitKey(1)==27:
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()