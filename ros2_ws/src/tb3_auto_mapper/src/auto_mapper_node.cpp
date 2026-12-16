#include <math.h>   // C 语言数学库：isfinite() 判断有效数字、M_PI 表示圆周率
#include <stdio.h>  // C 语言标准输出：printf()

#include "rclcpp/rclcpp.hpp"                     // ROS 2 核心库
#include "sensor_msgs/msg/laser_scan.hpp"        // 激光雷达消息格式
#include "geometry_msgs/msg/twist_stamped.hpp"   // 速度控制消息格式（带时间戳）

// ==================== 1. 用普通数字定义 3 种状态 ====================
#define STATE_FORWARD  0   // 状态 0：正常直行扫图
#define STATE_TURN     1   // 状态 1：原地避障转弯
#define STATE_BACKUP   2   // 状态 2：太近了，轻轻倒车

// ==================== 2. 速度与安全距离参数（单位：米 / 秒） ====================
double LINEAR_SPEED  = 0.16;  // 直行速度（建图要慢才稳）
double ANGULAR_SPEED = 0.45;  // 原地转弯速度
double STOP_DIST     = 0.50;  // 前方小于 0.50 米 -> 停下开始转弯
double RESUME_DIST   = 0.65;  // 转到前方大于 0.65 米 -> 才恢复直行（迟滞区间防抖）
double BACKUP_DIST   = 0.25;  // 前方小于 0.25 米 -> 太近了，先倒车脱困

// ==================== 3. 全局变量（保存传感器最新数据与小车当前状态） ====================
double g_front_min = 9.9;     // 前方扇区最近障碍距离
double g_left_min  = 9.9;     // 左侧扇区最近障碍距离
double g_right_min = 9.9;     // 右侧扇区最近障碍距离
int    g_has_scan  = 0;       // 0 表示还没收到过雷达数据，1 表示已收到

int    g_state     = STATE_FORWARD;  // 当前状态，默认先直行
double g_turn_dir  = 1.0;            // 转向方向：+1.0 表示左转，-1.0 表示右转

// ROS 2 的节点指针和速度发布器指针（定义成全局，方便各个函数直接用）
rclcpp::Node::SharedPtr g_node;
rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr g_cmd_pub;

// ==================== 4. 辅助函数：把角度整理到 [-180°, +180°] ====================
double normalize_degree(double deg) {
  while (deg > 180.0) {
    deg = deg - 360.0;
  }
  while (deg < -180.0) {
    deg = deg + 360.0;
  }
  return deg;
}

// ==================== 5. 发速度指令的函数 ====================
void send_speed(double v, double w) {
  geometry_msgs::msg::TwistStamped msg;
  msg.header.stamp = g_node->get_clock()->now();  // 填上当前时间戳
  msg.header.frame_id = "base_footprint";         // 填上小车底盘坐标系名
  msg.twist.linear.x = v;                         // 前后线速度（正=前进，负=后退）
  msg.twist.angular.z = w;                        // 旋转角速度（正=左转，负=右转）
  g_cmd_pub->publish(msg);                        // 发送出去
}

// ==================== 6. 回调函数：每收到一帧激光雷达数据就自动调用 ====================
void on_scan(const sensor_msgs::msg::LaserScan::SharedPtr msg) {
  double front_min = 9.9;
  double left_min  = 9.9;
  double right_min = 9.9;

  // 遍历这一圈的激光点
  int total_points = (int)msg->ranges.size();
  for (int i = 0; i < total_points; i++) {
    float dist = msg->ranges[i];

    // 跳过无效数据（NaN/无穷大）和太近的机身噪点（< 8 厘米）
    if (!isfinite(dist) || dist < 0.08f) {
      continue;
    }

    // 算出第 i 个激光点对应的角度（弧度转角度）
    double angle_rad = msg->angle_min + i * msg->angle_increment;
    double angle_deg = normalize_degree(angle_rad * 180.0 / M_PI);

    // 归类到 前 / 左 / 右 三个扇区，各自保留最小值
    if (angle_deg >= -30.0 && angle_deg <= 30.0) {
      if (dist < front_min) {
        front_min = dist;
      }
    } else if (angle_deg > 30.0 && angle_deg <= 90.0) {
      if (dist < left_min) {
        left_min = dist;
      }
    } else if (angle_deg >= -90.0 && angle_deg < -30.0) {
      if (dist < right_min) {
        right_min = dist;
      }
    }
  }

  // 更新到全局变量，供主循环决策使用
  g_front_min = front_min;
  g_left_min  = left_min;
  g_right_min = right_min;
  g_has_scan  = 1;
}

// ==================== 7. 状态机决策函数：决定这一刻小车怎么走 ====================
void decide_and_move() {
  // 还没收到第一帧雷达数据前，先不动
  if (g_has_scan == 0) {
    return;
  }

  double v = 0.0;  // 准备发的线速度
  double w = 0.0;  // 准备发的角速度

  // 情况 1：距离太近（< 0.25m），不管当前什么状态，立刻轻退脱困
  if (g_front_min < BACKUP_DIST) {
    if (g_state != STATE_BACKUP) {
      printf("距离过近 (%.2fm)，开始轻退脱困\n", g_front_min);
    }
    g_state = STATE_BACKUP;
    v = -0.06;
    w = g_turn_dir * 0.35;
  }
  // 情况 2：当前正在避障转弯中
  else if (g_state == STATE_TURN) {
    if (g_front_min > RESUME_DIST) {
      // 转到前方大于 0.65 米了，安全！切回直行继续扫图
      g_state = STATE_FORWARD;
      printf("前方开阔 (%.2fm)，恢复直行扫图\n", g_front_min);
      v = LINEAR_SPEED;
      w = 0.0;
    } else {
      // 还没转开，继续原地转
      v = 0.0;
      w = g_turn_dir * ANGULAR_SPEED;
    }
  }
  // 情况 3：当前正在正常直行（或刚倒完车）
  else {
    if (g_front_min < STOP_DIST) {
      // 前方遇到障碍（< 0.50m）：看看左边宽还是右边宽
      if (g_left_min >= g_right_min) {
        g_turn_dir = 1.0;   // 左边更宽，决定左转
        printf("前方遇障 (%.2fm)，左边更宽 (左=%.2fm, 右=%.2fm)，开始左转\n",
               g_front_min, g_left_min, g_right_min);
      } else {
        g_turn_dir = -1.0;  // 右边更宽，决定右转
        printf("前方遇障 (%.2fm)，右边更宽 (左=%.2fm, 右=%.2fm)，开始右转\n",
               g_front_min, g_left_min, g_right_min);
      }
      g_state = STATE_TURN;
      v = 0.0;
      w = g_turn_dir * ANGULAR_SPEED;
    } else {
      // 前方安全，稳稳往前开
      g_state = STATE_FORWARD;
      v = LINEAR_SPEED;
      w = 0.0;
    }
  }

  // 把算好的速度发给小车
  send_speed(v, w);
}

// ==================== 8. 主函数：和普通 C 程序一样从这里开始跑 ====================
int main(int argc, char **argv) {
  // 让 printf 立刻输出到屏幕，不缓存延迟
  setvbuf(stdout, NULL, _IONBF, 0);

  // 初始化 ROS 2
  rclcpp::init(argc, argv);

  // 创建一个叫 "auto_mapper_node" 的节点
  g_node = rclcpp::Node::make_shared("auto_mapper_node");

  // 创建发布者：往 /cmd_vel 发速度
  g_cmd_pub = g_node->create_publisher<geometry_msgs::msg::TwistStamped>("/cmd_vel", 10);

  // 创建订阅者：听 /scan 激光雷达，每来一帧就自动调用上面的 on_scan 函数
  auto scan_sub = g_node->create_subscription<sensor_msgs::msg::LaserScan>(
      "/scan", rclcpp::SensorDataQoS(), on_scan);
  (void)scan_sub;  // 防止编译器报“变量未使用”警告

  printf("自动避障建图节点已启动！等待激光雷达数据...（按 Ctrl+C 停止）\n");

  // 控制主循环：每秒执行 20 次（和单片机 while(1) 主循环一模一样）
  rclcpp::WallRate loop_rate(20);
  while (rclcpp::ok()) {
    rclcpp::spin_some(g_node);  // 收一下最新消息（有雷达数据就会自动跑 on_scan）
    decide_and_move();          // 根据最新距离做决定并发速度
    loop_rate.sleep();          // 睡一会儿，凑够 1/20 秒再跑下一轮
  }

  // 退出前清理
  rclcpp::shutdown();
  return 0;
}
