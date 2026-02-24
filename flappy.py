import pygame
import random

# 📱 iPad portrait
WIDTH, HEIGHT = 1012, 900

PIPE_WIDTH = 90
PIPE_GAP = 220

GRAVITY = 0.55
JUMP = -10
PIPE_SPEED = 5


class FlappyGame:
    def __init__(self, render=True):
        self.render = render

        if self.render:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Flappy Bird AI")
            self.clock = pygame.time.Clock()

            # Background
            self.bg = pygame.image.load("assets/bg.webp").convert()
            self.bg = pygame.transform.scale(self.bg, (WIDTH, HEIGHT))

            # 🐦 Chim to hơn
            self.bird_img = pygame.image.load("assets/bird.png").convert_alpha()
            self.bird_img = pygame.transform.scale(self.bird_img, (84, 63))


            self.font = pygame.font.SysFont("Arial", 36, bold=True)

        self.reset()

    def reset(self):
        self.bird_x = 200
        self.bird_y = HEIGHT // 2
        self.velocity = 0
        
        self.bird_w = 84
        self.bird_h = 63

        self.pipe_x = WIDTH + 250
        self.pipe_y = random.randint(300, HEIGHT - 300)

        self.score = 0
        return self.get_state()

    def get_state(self):
        # Khoảng cách từ chim đến cột (độ cao)
        top_pipe_bottom = self.pipe_y - PIPE_GAP
        bottom_pipe_top = self.pipe_y
        
        return [
            self.bird_y / HEIGHT,
            self.velocity / 20,  # Normalize tốt hơn
            (self.pipe_x - self.bird_x) / WIDTH,
            (top_pipe_bottom - self.bird_y) / HEIGHT,  # Khoảng cách từ chim đến mép trên cột
            (bottom_pipe_top - self.bird_y) / HEIGHT   # Khoảng cách từ chim đến mép dưới cột
        ]

    def step(self, action):
        reward = 0.1  # Reward lớn hơn cho mỗi frame sống sót
        done = False

        if action == 1:
            self.velocity = JUMP

        self.velocity += GRAVITY
        self.bird_y += self.velocity
        self.pipe_x -= PIPE_SPEED

        # Penalty khi bay quá cao hoặc quá thấp
        if self.bird_y < 50 or self.bird_y > HEIGHT - 50:
            reward -= 0.5

        if self.pipe_x < -PIPE_WIDTH:
            self.pipe_x = WIDTH
            self.pipe_y = random.randint(300, HEIGHT - 300)
            reward += 25  # Bonus lớn cho vượt qua cột
            self.score += 1

        # 🟥 HITBOX CHUẨN (CHẠM LÀ CHẾT)
        HITBOX_MARGIN = 20
        PIPE_MARGIN = 8

        bird_rect = pygame.Rect(
            self.bird_x - self.bird_w // 2,
            self.bird_y - self.bird_h // 2,
            self.bird_w - HITBOX_MARGIN,
            self.bird_h - HITBOX_MARGIN
        )

        top_pipe_rect = pygame.Rect(
            self.pipe_x,
            0,
            PIPE_WIDTH,
            self.pipe_y - PIPE_GAP
        )

        bottom_pipe_rect = pygame.Rect(
            self.pipe_x,
            self.pipe_y,
            PIPE_WIDTH,
            HEIGHT
        )

        top_pipe_rect.inflate_ip(-PIPE_MARGIN, 0)
        bottom_pipe_rect.inflate_ip(-PIPE_MARGIN, 0)
        if (
            bird_rect.top <= -10 or
            bird_rect.bottom >= HEIGHT + 10 or
            bird_rect.colliderect(top_pipe_rect) or
            bird_rect.colliderect(bottom_pipe_rect)
        ):
            reward = -30
            done = True
        if self.render:
            self.draw(bird_rect, top_pipe_rect, bottom_pipe_rect)
        return self.get_state(), reward, done

    def draw(self, bird_rect, top_pipe_rect, bottom_pipe_rect):
        self.screen.blit(self.bg, (0, 0))

        # Chim xoay
        angle = max(-35, min(35, -self.velocity * 3))
        bird_rotated = pygame.transform.rotate(self.bird_img, angle)
        bird_draw_rect = bird_rotated.get_rect(center=bird_rect.center)
        self.screen.blit(bird_rotated, bird_draw_rect.topleft)

        # Ống (thật hơn)
        PIPE_BODY = (85, 200, 85)
        PIPE_BORDER = (0, 120, 0)
        PIPE_HEAD_H = 28

        def draw_pipe(rect, upside=False):
            pygame.draw.rect(self.screen, PIPE_BODY, rect)
            pygame.draw.rect(self.screen, PIPE_BORDER, rect, 4)

            head_y = rect.bottom - PIPE_HEAD_H if upside else rect.top
            pygame.draw.rect(
                self.screen,
                (110, 230, 110),
                (rect.x - 6, head_y, rect.width + 12, PIPE_HEAD_H),
                border_radius=6
            )

        draw_pipe(top_pipe_rect, upside=True)
        draw_pipe(bottom_pipe_rect)

        # Score
        score_text = self.font.render(f"Score: {self.score}", True, (255, 255, 255))
        self.screen.blit(score_text, (30, 30))

        pygame.display.update()
        self.clock.tick(60)
