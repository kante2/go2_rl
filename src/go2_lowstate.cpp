#include <arpa/inet.h>

#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <thread>

#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/idl/go2/LowState_.hpp>

namespace {
volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int)
{
    stop_requested = 1;
}
}

int main(int argc, char** argv)
{
    if (argc != 2) {
        std::cerr << "Usage: " << argv[0] << " <local-go2-network-ipv4>\n";
        return 2;
    }

    in_addr address{};
    if (inet_pton(AF_INET, argv[1], &address) != 1) {
        std::cerr << "Invalid local IPv4 address: " << argv[1] << '\n';
        return 2;
    }

    const std::string config =
        std::string("<CycloneDDS><Domain><General><Interfaces><NetworkInterface address=\"") +
        argv[1] + "\"/></Interfaces></General></Domain></CycloneDDS>";

    using LowState = unitree_go::msg::dds_::LowState_;
    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);

    try {
        if (setenv("CYCLONEDDS_URI", config.c_str(), 1) != 0) {
            std::cerr << "Could not configure Cyclone DDS.\n";
            return 1;
        }
        unitree::robot::ChannelFactory::Instance()->Init(0);
        unitree::robot::ChannelPublisher<LowState> publisher("rt/go2/lowstate");
        publisher.InitChannel();

        unitree::robot::ChannelSubscriber<LowState> subscriber("rt/lowstate");
        subscriber.InitChannel([&publisher](const void* message) {
            publisher.Write(*static_cast<const LowState*>(message));
        }, 1);

        std::cout << "Forwarding /lowstate to /go2/lowstate" << std::endl;
        while (!stop_requested) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    } catch (const std::exception& error) {
        std::cerr << "Go2 LowState receiver: " << error.what() << '\n';
        return 1;
    }
}
